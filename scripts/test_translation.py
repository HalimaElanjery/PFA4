import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from backend.app import translate_to_english, get_translation_pipeline

text = "Le produit est de très mauvaise qualité. Il s'est cassé dès le premier jour d'utilisation."
print('Text:', text)
print('Likely French translation pipeline:')
translator = get_translation_pipeline()
print('translator:', translator)
translated = translate_to_english(text)
print('translated:', translated)
