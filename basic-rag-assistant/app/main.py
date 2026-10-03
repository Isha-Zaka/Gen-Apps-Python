from pathlib import Path


file_path = Path("data/knowledge.txt")

text = file_path.read_text()



def split_text(text:str, chunk_size:int=200)->list[str]:
    chunks = []
    
    for start in range(0, len(text), chunk_size):
        end = start + chunk_size
        chunk = text[start:end]
        
        chunks.append(chunk)
        
    return chunks


chunks = split_text(text)


for index, chunk in enumerate(chunks):
    print(f"\n--- Chunk {index + 1} ---")
    print(chunk)
    