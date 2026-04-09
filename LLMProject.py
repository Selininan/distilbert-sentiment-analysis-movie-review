import pandas as pd
from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments, pipeline
import gradio as gr
import warnings
warnings.filterwarnings('ignore')

print("1. Aşama: Senin verilerin okunuyor...")
# Aynı klasördeki dosyaları okuyoruz
train_df = pd.read_csv("C:/Users/VENTO/Downloads/archive/train_data (1).csv", header=None, engine="python", on_bad_lines="skip")
test_df = pd.read_csv("C:/Users/VENTO/Downloads/archive/test_data (1).csv", header=None, engine="python", on_bad_lines="skip")

train_df = train_df.rename(columns={0: "text", 1: "label"})
test_df = test_df.rename(columns={0: "text", 1: "label"})

# .sample() kısımlarını sildik, verinin tamamını kullanacak

train_df = train_df.dropna()
test_df = test_df.dropna()

train_dataset = Dataset.from_pandas(train_df)
test_dataset = Dataset.from_pandas(test_df)

print("2. Aşama: Beyin (BERT Modeli) indiriliyor...")
model_adi = "distilbert-base-uncased"
tokenizer = AutoTokenizer.from_pretrained(model_adi)
model = AutoModelForSequenceClassification.from_pretrained(model_adi, num_labels=2)

def tokenize_et(ornekler):
    return tokenizer(ornekler["text"], padding="max_length", truncation=True, max_length=128)

tokenized_train = train_dataset.map(tokenize_et, batched=True)
tokenized_test = test_dataset.map(tokenize_et, batched=True)

print("3. Aşama: Yapay Zeka senin verilerinle EĞİTİLİYOR! Lütfen bekle... 🚀")
training_args = TrainingArguments(
    output_dir="./sonuclar",
    num_train_epochs=8,          
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    logging_dir='./loglar',
    use_cpu=True # Bilgisayarını yormamak için işlemciyi kullanıyoruz
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_train,
    eval_dataset=tokenized_test,
)

trainer.train()
print("✅ Eğitim Bitti! Yapay Zeka artık akıllı.")

print("4. Aşama: Web Sitesi (Arayüz) Açılıyor...")
kendi_modelimiz = pipeline("text-classification", model=model, tokenizer=tokenizer)

def test_et(yorum):
    sonuc = kendi_modelimiz(yorum)[0]
    etiket = sonuc['label']
    skor = sonuc['score'] * 100
    
    if etiket == 'LABEL_1':
        return f"🟢 OLUMLU (Eminlik: %{skor:.1f})"
    else:
        return f"🔴 OLUMSUZ (Eminlik: %{skor:.1f})"

arayuz = gr.Interface(
    fn=test_et, 
    inputs=gr.Textbox(lines=4, placeholder="İngilizce bir şeyler yaz (Örn: I loved this!)..."), 
    outputs=gr.Textbox(label="Senin Yapay Zekanın Kararı"),
    title="🚀 Benim Kendi Yapay Zekam (NLP Projesi)",
    description="Bu model, VS Code üzerinde benim bilgisayarımdaki veri seti ile eğitilmiştir."
)

arayuz.launch(share=False)