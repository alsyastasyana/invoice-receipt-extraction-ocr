from pipeline.train_utils import id2label

def extract_entities(words, predictions, word_ids):
    entities = []
    current_entity = None
    previous_word_idx = None
    
    for pred, word_idx in zip(predictions, word_ids):
        # Abaikan token spesial [CLS], [SEP], dan padding (None)
        if word_idx is None:
            continue
            
        # Kita hanya ambil prediksi dari subkata PERTAMA dari sebuah kata
        if word_idx != previous_word_idx:
            word = words[word_idx]
            label = id2label[pred]
            
            if label.startswith("B-"):
                if current_entity: entities.append(current_entity)
                current_entity = {"label": label[2:], "text": word}
            elif label.startswith("I-") and current_entity:
                current_entity["text"] += f" {word}"
            else:
                if current_entity:
                    entities.append(current_entity)
                    current_entity = None
                    
        previous_word_idx = word_idx
        
    if current_entity:
        entities.append(current_entity)
        
    return entities