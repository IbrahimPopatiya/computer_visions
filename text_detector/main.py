import pytesseract
from PIL import Image
from easyocr import Reader


pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

image_path = './images/img_17.jpg'

# text = pytesseract.image_to_string(Image.open(image_path),lang='eng')
# print(text)



reader = Reader(['en'])
text = ''
results = reader.readtext(Image.open(image_path))
for result in results:
    text = text+result[1] + ' '
text  = text[:-1]    
print(text)