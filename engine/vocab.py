"""Label vocabularies: scenes for CLIP zero-shot tagging, animal groups for the detectors,
and query synonyms used by the search engine."""
import re

# name -> CLIP prompt text. Each prompt is wrapped in several templates (prompt ensembling).
SCENES = {
    "beach": "a sandy beach by the sea",
    "ocean": "the open ocean with waves",
    "lake or river": "a lake or a river",
    "waterfall": "a waterfall",
    "underwater": "an underwater scene",
    "mountains": "mountains and hills",
    "snow": "a snowy landscape",
    "desert": "a desert with sand dunes",
    "forest": "a forest with trees",
    "jungle": "a tropical jungle",
    "grassland": "an open grassy field",
    "savanna": "the african savanna",
    "farm": "a farm with fields and barns",
    "garden": "a garden with flowers",
    "park": "a city park",
    "sky": "the sky with clouds",
    "sunset": "a sunset or sunrise",
    "city street": "a busy city street",
    "road": "a road or highway with traffic",
    "city skyline": "a city skyline",
    "building exterior": "the outside of a building",
    "temple or church": "a temple, church or historic monument",
    "stadium": "a sports stadium or playing field",
    "swimming pool": "a swimming pool",
    "playground": "a playground",
    "market": "a market or shopping street",
    "restaurant": "a restaurant or cafe",
    "kitchen": "a kitchen",
    "dining table": "food and drinks on a table",
    "living room": "a living room",
    "bedroom": "a bedroom",
    "bathroom": "a bathroom",
    "office": "an office with desks and computers",
    "classroom": "a classroom",
    "shop": "the inside of a shop or supermarket",
    "gym": "a gym",
    "stage": "a concert stage or performance",
    "airport": "an airport",
    "train station": "a train station",
    "parking lot": "a parking lot",
    "laboratory": "a science laboratory",
    "cave": "a cave",
    "outer space": "outer space, planets or stars",
    "rocket launch": "a rocket launch",
    "zoo": "animals in a zoo enclosure",
    "aquarium": "an aquarium",
    "studio portrait": "a studio portrait against a plain background",
    "screen or text": "a screen with text, a title card or a slide",
    "cartoon": "a cartoon drawing or an animated film",
}
# generic prompts that an animal must beat before CLIP confirms it
NEGATIVES = ["a landscape", "a building", "an object", "a person", "food", "a plant or flower",
             "a pattern or texture", "a vehicle", "the sky", "a room"]
TEMPLATES = ["a photo of {}.", "a video frame showing {}.", "a picture of {}."]
SETTING = {"indoors": "an indoor scene inside a room", "outdoors": "an outdoor scene"}
LIGHT = {"daytime": "a scene in daylight", "night": "a scene at night in the dark"}

COCO_CLASSES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat", "traffic light",
    "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
    "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove", "skateboard", "surfboard",
    "tennis racket", "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard",
    "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase",
    "scissors", "teddy bear", "hair drier", "toothbrush"]
COCO_ANIMALS = {"bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe"}

# ImageNet-1k class index ranges -> animal group (classes 0-397 are animals)
IMAGENET_GROUPS = [
    (0, 6, "fish"), (7, 24, "bird"), (25, 32, "amphibian"), (33, 37, "turtle"), (38, 48, "lizard"),
    (49, 50, "crocodile"), (51, 51, "reptile"), (52, 68, "snake"), (69, 69, "sea creature"),
    (70, 77, "spider"), (78, 79, "insect"), (80, 100, "bird"), (101, 101, "elephant"),
    (102, 106, "mammal"), (107, 126, "sea creature"), (127, 146, "bird"), (147, 148, "whale"),
    (149, 150, "seal"), (151, 268, "dog"), (269, 272, "wolf"), (273, 275, "wild dog"),
    (276, 276, "hyena"), (277, 280, "fox"), (281, 285, "cat"), (286, 293, "big cat"),
    (294, 297, "bear"), (298, 299, "mongoose"), (300, 320, "insect"), (321, 326, "butterfly"),
    (327, 329, "sea creature"), (330, 332, "rabbit"), (333, 338, "rodent"), (339, 339, "horse"),
    (340, 340, "zebra"), (341, 343, "pig"), (344, 344, "hippo"), (345, 347, "cattle"),
    (348, 350, "goat"), (351, 353, "antelope"), (354, 355, "camel"), (356, 362, "weasel"),
    (363, 364, "mammal"), (365, 384, "monkey"), (385, 386, "elephant"), (387, 388, "panda"),
    (389, 397, "fish"),
]
# which ImageNet groups may give a species name to a COCO detection
COMPATIBLE = {
    "dog": {"dog", "wolf", "wild dog", "fox"}, "cat": {"cat", "big cat"}, "bird": {"bird"},
    "horse": {"horse"}, "zebra": {"zebra", "horse"}, "cow": {"cattle"}, "sheep": {"goat"},
    "elephant": {"elephant"}, "bear": {"bear", "panda"}, "giraffe": set(),
}
# words that make a group easier to find ("monkey" also matches "primate", ...)
GROUP_ALIASES = {
    "monkey": ["primate", "ape"], "big cat": ["lion", "tiger", "leopard", "cheetah", "wild cat"],
    "cattle": ["cow", "bull", "ox"], "goat": ["sheep", "ram"], "wild dog": ["dog"], "wolf": ["dog"],
    "sea creature": ["sea life", "marine"], "seal": ["sea lion"], "spider": ["arachnid"],
    "butterfly": ["insect", "moth"],
}


def imagenet_group(index):
    for lo, hi, name in IMAGENET_GROUPS:
        if lo <= index <= hi:
            return name
    return None


# Query words -> canonical tag names
SYNONYMS = {
    "puppy": "dog", "puppies": "dog", "doggy": "dog", "hound": "dog", "canine": "dog",
    "kitten": "cat", "kitty": "cat", "kittens": "cat", "feline": "cat",
    "pony": "horse", "foal": "horse", "stallion": "horse", "mare": "horse",
    "cattle": "cow", "cows": "cow", "bull": "cow", "calf": "cow", "ox": "cow",
    "lamb": "sheep", "ram": "sheep",
    "ape": "monkey", "primate": "monkey", "baboon": "monkey", "chimp": "monkey",
    "chimpanzee": "monkey", "gorilla": "monkey",
    "people": "person", "man": "person", "woman": "person", "men": "person", "women": "person",
    "human": "person", "humans": "person", "child": "person", "children": "person",
    "kid": "person", "kids": "person", "boy": "person", "girl": "person", "crowd": "person",
    "player": "person", "players": "person",
    "automobile": "car", "motorbike": "motorcycle", "bike": "bicycle", "plane": "airplane",
    "aeroplane": "airplane", "ship": "boat", "phone": "cell phone", "laptop": "laptop",
    "tv": "tv", "television": "tv", "sofa": "couch",
    "sea": "ocean", "seaside": "beach", "shore": "beach", "coast": "beach",
    "woods": "forest", "trees": "forest", "field": "grassland", "meadow": "grassland",
    "hills": "mountains", "mountain": "mountains", "street": "city street", "traffic": "road",
    "highway": "road", "space": "outer space", "stars": "outer space", "planet": "outer space",
    "dusk": "sunset", "sunrise": "sunset", "dawn": "sunset", "evening": "sunset",
    "indoor": "indoors", "inside": "indoors", "outdoor": "outdoors", "outside": "outdoors",
    "nighttime": "night", "dark": "night", "day": "daytime", "daylight": "daytime",
    "temple": "temple or church", "church": "temple or church", "monument": "temple or church",
    "river": "lake or river", "lake": "lake or river", "cafe": "restaurant", "food": "dining table",
    "rocket": "rocket launch", "launch": "rocket launch", "flowers": "garden", "flower": "garden",
    "lion": "big cat", "tiger": "big cat", "leopard": "big cat", "cheetah": "big cat",
    "animals": "animal", "wildlife": "animal", "pet": "animal", "pets": "animal",
}
NUMBERS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
           "eight": 8, "nine": 9, "ten": 10, "a": 1, "an": 1, "single": 1, "pair": 2}
STOPWORDS = {"a", "an", "the", "of", "in", "on", "at", "with", "and", "or", "to", "is", "are",
             "some", "show", "me", "find", "where", "when", "scene", "scenes", "video", "clip",
             "moment", "shot", "there", "this", "that", "for", "by", "from", "near", "next",
             "its", "it", "his", "her", "their", "my", "photo", "picture", "frame", "any"}


def words(text):
    return re.findall(r"[a-z0-9]+", text.lower())


IRREGULAR = {"buses": "bus", "geese": "goose", "mice": "mouse", "wolves": "wolf", "knives": "knife",
             "leaves": "leaf", "people": "person", "oxen": "ox", "fish": "fish", "sheep": "sheep",
             "deer": "deer", "houses": "house", "giraffes": "giraffe"}


def singular(w):
    if w in IRREGULAR:
        return IRREGULAR[w]
    if w in SYNONYMS or len(w) <= 3:
        return w
    if w.endswith("ies"):
        return w[:-3] + "y"
    if w.endswith(("ches", "shes", "sses", "xes")):
        return w[:-2]
    if w.endswith("s") and not w.endswith("ss"):
        return w[:-1]
    return w
