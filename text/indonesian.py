"""
Indonesian text processing using g2p-id library
"""
import re
from g2p_id import G2p

# Initialize the Indonesian G2P converter
_g2p = G2p()

def indonesian_to_phonemes(text):
    """
    Convert Indonesian text to phonemes using g2p-id
    """
    # Clean the text
    text = text.strip()
    
    # Convert to phonemes
    phonemes = _g2p(text)
    
    # Join phonemes with spaces and wrap in curly braces for FastSpeech2 format
    phoneme_string = "{" + " ".join(phonemes) + "}"
    
    return phoneme_string

def indonesian_cleaners(text):
    """
    Indonesian text cleaner that converts text to phonemes
    """
    return indonesian_to_phonemes(text)
