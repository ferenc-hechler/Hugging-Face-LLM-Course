from datasets import load_dataset
from transformers import AutoTokenizer

# These will use different templates automatically
#mistral_tokenizer = AutoTokenizer.from_pretrained("mistralai/Mistral-7B-Instruct-v0.1")
smol_tokenizer = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM2-135M-Instruct")


def convert_to_chatml(example):
    chat = smol_tokenizer.apply_chat_template(example["messages"], tokenize=False)
    return {"text": chat}
    
    
def main():
    # Load the dataset
    dataset = load_dataset("HuggingFaceTB/smoltalk", 'everyday-conversations')

    print(dataset["train"].column_names)

    # Convert the dataset to the desired format
    converted_dataset = dataset.map(convert_to_chatml , remove_columns=dataset["train"].column_names) # batched=True, 

    # Print a sample from the converted dataset
    print(converted_dataset["train"][0])
    
    
if __name__ == "__main__":    main()