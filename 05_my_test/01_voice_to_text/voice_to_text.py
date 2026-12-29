from hezar.models import Model
import os

model = Model.load("hezarai/whisper-small-fa")

text_list = []

for file in os.listdir("data"):
    if file.endswith(".mp3"):
        try:
            transcripts = model.predict(f"data/{file}")
            text_list.append(transcripts)
            print(transcripts)
        except:
            print(f"Error processing file: {file}")


with open("transcripts.txt", "w", encoding="utf-8") as f:
    for transcript in text_list:
        f.write(transcript[0]["text"] + "\n")  