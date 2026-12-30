# Keyingi so‘zni bashorat qilish — RNN

O‘zbekcha matn ketma-ketligidan keyin kelishi mumkin bo‘lgan so‘zni so‘z darajasidagi recurrent neyron tarmoq (RNN) yordamida bashorat qiluvchi o‘quv loyihasi. Model PyTorch’da yozilgan, natijani Streamlit interfeysida ko‘rsatadi.

## Saytni ishga tushirish

PowerShell’da loyiha papkasiga o‘ting:

```powershell
cd "H:\ML course\next-word-rnn"
..\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python serve.py
```

Sayt `http://127.0.0.1:8765` manzilida ochiladi. Bashorat API ham shu server ichida ishlaydi. Model hali o‘qitilmagan bo‘lsa, sayt demo rejimida namuna matndan mos davomlarni chiqaradi.

Mazmunli bashorat uchun avval modelni o‘qiting:

```powershell
python -m src.train
python serve.py
```

O‘qitilgan `models/next_word_rnn.pth` mavjud bo‘lsa, sayt uni avtomatik ishlatadi. Hozirgi `data/matn.txt` kichik namuna to‘plami bo‘lib, loyiha ishlashini ko‘rsatishga mo‘ljallangan; yaxshiroq bashorat uchun uni kattaroq va toza o‘zbekcha matn korpusi bilan almashtiring.

## O‘qitish sozlamalari

```powershell
python -m src.train --data data/matn.txt --epochs 100 --context 5 --hidden-size 128 --lr 0.003
```

`--context` oldingi nechta token modelga berilishini belgilaydi. Matn UTF-8 bo‘lishi kerak. O‘qitishdan keyin `models/next_word_rnn.pth` va `models/vocab.json` yaratiladi. GPU bo‘lsa avtomatik ishlatiladi, aks holda CPU’da o‘qitiladi.

## Tuzilishi

```text
web/index.html      # Zamonaviy web sahifa
web/style.css       # Sahifa dizayni
web/app.js          # Interfeys va API bilan aloqa
serve.py            # Sayt serveri va bashorat API
app.py              # Muqobil Streamlit interfeysi
src/model.py        # Embedding + oddiy RNN + chiqish qatlami
src/train.py        # O‘qitish va checkpoint saqlash
src/text_utils.py   # Tokenlash va lug‘at
data/matn.txt       # O‘zbekcha demo matn
models/             # O‘qitilgan model fayllari
```

## Cheklovlar

Namuna korpusi juda kichik va faqat demo uchun; modelning bilim doirasi shu korpus bilan cheklangan. So‘z lug‘atda bo‘lmasa `<unk>` tokeniga aylanadi. Bu loyiha tilni tushunish yoki keyingi so‘zni kafolatli topishni da’vo qilmaydi; kattaroq, turli mavzudagi korpus va GPU bo‘lmagan holatda uzoqroq o‘qitish talab qilinishi mumkin.
