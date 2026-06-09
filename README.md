# Finansal Akıl Yürütme için GRPO ile Küçük Dil Modeli Eğitimi

Bu proje, büyük dil modellerinin akıl yürütme yeteneğini, çok daha küçük ve düşük maliyetli bir modele aktarmayı amaçlar. Öğretmen model olarak DeepSeek-R1 kullanılarak yapılandırılmış finansal akıl yürütme verisi üretilmiş; Qwen2.5-0.5B-Instruct modeli bu veriyle GRPO (Group Relative Policy Optimization) yöntemiyle eğitilmiştir.

## Yöntem (Pipeline)

1. **Veri Toplama** (`data_preparation.py`): StockNet tweet/haber metinleri, yfinance ile fiyat/hacim, RSI ve MACD göstergeleri, FED faiz oranı ve dolaşımdaki dolar verisinin tek tabloda birleştirilmesi.
2. **Bilgi Damıtması** (`main.py`, `create_dataset.ipynb`): Her günün verisi DeepSeek-R1'e sorularak analiz–gerekçe–öneri (BUY/SELL) biçiminde yapılandırılmış cevaplar üretilir ve veritabanına kaydedilir.
3. **GRPO Eğitimi** (`qwen_grpo_training.ipynb`): Qwen2.5-0.5B modeli, üretilen veriyle GRPO + LoRA kullanılarak eğitilir.
4. **Arayüz** (`interface.py`): FastAPI arka uç + Streamlit ön uç ile sohbet arayüzü.

## Kullanılan Teknolojiler

Python, PyTorch, Transformers, TRL (GRPO), PEFT (LoRA), vLLM, FastAPI, Streamlit, SQLite, yfinance, ta.

## Çalıştırma

```bash
# Backend
python -m uvicorn main:app --reload
# Arayüz (ayrı terminalde)
python -m streamlit run interface.py
```

> Not: `main.py`, DeepSeek API'sine bağlanır ve `.env` dosyasından `DEEPSEEK_API_KEY` okur. Eğitim aşaması GPU gerektirir.

