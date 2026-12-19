import torch
import gc
from transformers import LayoutLMv3ForTokenClassification, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, TaskType, prepare_model_for_kbit_training

def clear_memory():
    gc.collect()
    torch.cuda.empty_cache()

def run_test(batch_size):
    print(f"\n=== Menguji QLoRA dengan Batch Size: {batch_size} ===")
    clear_memory()
    
    try:
        # 1. Konfigurasi Kuantisasi 4-bit
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
            llm_int8_skip_modules=["classifier"],
        )

        # 2. Load model dasar dalam 4-bit
        model_name = "microsoft/layoutlmv3-base"
        model = LayoutLMv3ForTokenClassification.from_pretrained(
            model_name, 
            num_labels=31,
            quantization_config=bnb_config,
            device_map={"": 0}
        )
        
        # 3. Pindahkan ke GPU secara eksplisit
        if str(model.device) == 'cpu':
            model = model.to('cuda')
            
        # 4. Persiapan untuk training k-bit
        # PERUBAHAN: Matikan gradient checkpointing secara eksplisit
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=False)  # <-- KUNCI
        
        # 5. Konfigurasi LoRA
        lora_config = LoraConfig(
            task_type=TaskType.TOKEN_CLS,
            r=8, 
            lora_alpha=16,
            target_modules=["query", "value"],
            lora_dropout=0.1,
            bias="none",
        )
        model = get_peft_model(model, lora_config)
        
        # 6. Buat Dummy Input
        seq_len = 512
        dummy_input = {
            "input_ids": torch.randint(0, 1000, (batch_size, seq_len)).cuda(),
            "attention_mask": torch.ones((batch_size, seq_len)).cuda().long(),
            "bbox": torch.randint(0, 1000, (batch_size, seq_len, 4)).cuda(),
            "pixel_values": torch.randn((batch_size, 3, 224, 224)).cuda().half(),
            "labels": torch.randint(0, 31, (batch_size, seq_len)).cuda(),
        }
        
        # 7. Forward & Backward Pass
        print("  -> Menjalankan Forward & Backward pass...")
        outputs = model(**dummy_input)
        loss = outputs.loss
        loss.backward()
        
        # 8. Ukur VRAM
        max_mem = torch.cuda.max_memory_allocated() / (1024 ** 3)
        print(f"  ✅ SUKSES! Loss: {loss.item():.4f}")
        print(f"  📊 VRAM Maksimal terpakai: {max_mem:.2f} GB")
        
        del model, dummy_input, outputs, loss
        clear_memory()
        return True, max_mem
        
    except torch.cuda.OutOfMemoryError:
        print(f"  ❌ GAGAL: Out of Memory (OOM) pada Batch Size {batch_size}!")
        clear_memory()
        return False, 0
    except Exception as e:
        print(f"  ⚠️ Error lain: {e}")
        clear_memory()
        return False, 0

if __name__ == "__main__":
    if not torch.cuda.is_available():
        print("GPU tidak terdeteksi.")
        exit()
        
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    
    success, vram = run_test(batch_size=2)
    
    if not success:
        print("\nMencoba turun ke Batch Size 1...")
        run_test(batch_size=1)