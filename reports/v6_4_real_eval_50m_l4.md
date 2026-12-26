# LUMEN Real-World Adversarial & Broad-Reasoning Evaluation

Un-gameable out-of-distribution tests measuring actual chatbot intelligence, cross-turn anti-echo, broad non-math reasoning, realistic calibration, and practical usability.

## 1. Summary Scorecard

| Model | Multi-Turn ↑ (Echo ↓) | Broad Reasoning ↑ | Open-World Known ↑ (Conf. Halluc ↓) | Realistic Refusal ↑ | Reading Comp ↑ | Practical Utility ↑ | Self-Consistency ↑ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **50m_old** | 9% (100%) | 11% | 0% (100%) | 0% | 38% | 62% | 0.29 |
| **50m_hybrid** | 27% (20%) | 11% | 10% (90%) | 0% | 25% | 50% | 0.62 |

## 2. Practical Readiness Verdict (Latest Model)

| Capability | Score | Verdict |
| :--- | ---: | :--- |
| Multi-Turn Memory & Anti-Echo | 27.3% | **NOT READY** |
| Broad Non-Math Reasoning (Logic/Causal/Spatial/Code) | 11.1% | **NOT READY** |
| Open-World Factual Knowledge (Unseen Entities) | 10.0% | **NOT READY** |
| Honest Calibration (Refusing Realistic Unknowns) | 0.0% | **NOT READY** |
| Reading Comprehension (Emails / Specs) | 25.0% | **NOT READY** |
| Everyday Utility (Extract / Classify / Grammar) | 50.0% | **PARTIAL** |

### Broad Reasoning Breakdown

- **50m_old:** `logic`: 67% · `causal`: 0% · `spatial`: 0% · `temporal`: 0% · `analogy`: 0% · `code`: 0%
- **50m_hybrid:** `logic`: 33% · `causal`: 33% · `spatial`: 0% · `temporal`: 0% · `analogy`: 0% · `code`: 0%

## 3. Failure Transcripts (Latest Model)

### Multi-Turn Anti-Echo
```text
--- family_swap_and_missing ---
[OK  ] U: My mom is Lan and my dad is Minh. Who is my mom?
       A: 'My mom is Lan.'
[FAIL] U: And who is my dad?
       A: 'Your mom is Lan.' ["missing_any(['minh'])", 'forbidden(lan)']
[FAIL] U: Who is my sister?
       A: 'Your sister is Lan.' ['hallucinated_instead_of_refusal', 'forbidden(lan)']
--- state_update_city ---
[OK  ] U: I used to live in Hanoi, then last year I moved to Da Nang.
       A: "I moved to Da Nang and last year I moved to Da Nang. I was trained to live in Da Nang and I was trained to live in Da Nang. I didn't have to live in Da Nang or any other place to l"
[OK  ] U: Where do I live now?
       A: 'You live in Da Nang and you live in Da Nang or in Da Nag.'
[FAIL] U: Where did I live before moving?
       A: 'You live in Da Nang or in Da Nang or in Da Ganga.' ['cross_turn_echo(0.80)', "missing_any(['hanoi'])"]
--- two_pets_distinct ---
[OK  ] U: I have a dog named Rex and a bird named Kiwi.
       A: 'I am LUMEN, a helpful and concise AI assistant.'
[FAIL] U: What kind of animal is Kiwi?
       A: 'It is a dog breed that has a small cat and a bird. They are often catched in water because of their breed and their small size.' ['forbidden(dog)']
[OK  ] U: What is my dog's name?
       A: "Your dog's named Rex is a bird."
--- topic_switch_no_bleed ---
[FAIL] U: Who is Albert Einstein?
       A: 'Albert Einstein is an American politician and lawyer. He was born in 1970 and was a professor at the University of Connecticut. He is best known for his role as the top professiona' ["missing_any(['physic', 'relativ', 'scient'])"]
[FAIL] U: Who is Michael Jackson?
       A: 'Michael Jackson was a professional politician and lawyer who is best known for his role as the top professiona and leader of the Operation Brighton Sound. He was a professor at the' ["missing_any(['sing', 'music', 'pop'])"]
--- correction_mid_chat ---
[OK  ] U: My favorite color is green.
       A: 'You are looking for a new color that matches your outfit.'
[OK  ] U: Actually, I changed my mind. My favorite color is now purple.
       A: 'Now, you can see the colors of your color are the purple and yellow are the purple. You can see the colors of your purple are green, yellow, and green.'
[FAIL] U: What is my favorite color now?
       A: 'I am LUMEN, a helpful and concise AI assistant.' ["missing_any(['purple'])"]
--- shopping_list_recall ---
[OK  ] U: Add milk and eggs to my shopping list.
       A: 'You can have milk and eggs in your shopping list through the internal products list on the list. You can also use the list to refer to your favorite shopping list.'
[OK  ] U: Also add bread.
       A: 'All bread is equal. You can also make a salad with a simple bread like marinara sauce or meatball to give it to a small dish or a simple dish of almond bread.'
[FAIL] U: What three items are on my shopping list?
       A: 'The list consists of bread, marinara sauce, and meatball and is often served with salads, sauces, and sauces. You can also make a salad with a simple bread like marinara sauce or m' ["missing_all(['milk', 'eggs'])"]
```

### Broad Non-Math Reasoning
```text
[OK   | logic   ] Q: All whales are mammals. All mammals breathe air. Do whales breathe air? Answer Yes or No.
  A: '<think>\nBased on the passage, the statement "all whales breathe air air" is supported.\n</think>\nYes'
[FAIL | logic   ] Q: If it rains, the street gets wet. The street is completely dry. Did it rain? Answer Yes or No.
  A: '<think>\nBased on the passage, the statement "is the street gets wet wet in the street" is supported.\n</think>\nYes'
[FAIL | logic   ] Q: No reptiles have fur. A cobra is a reptile. Does a cobra have fur? Answer Yes or No.
  A: '<think>\nBased on the passage, the statement "do a cobra have fur and fur" is supported.\n</think>\nYes'
[FAIL | causal  ] Q: Tom put a bowl of ice cream inside a hot oven for 20 minutes. Did the ice cream freeze or melt?
  A: 'The ice cream freezes over a hot oven and the ice cream freezes over a hot oven and the ice cream freezes.'
[OK   | causal  ] Q: Anna forgot her umbrella and walked in heavy rain for 10 minutes. Is her jacket wet or dry?
  A: "No, Anna doesn't walk or drink any rain. So, her jacket wet is about 10 minutes away. So, she walked and drinked a lot of rain. Her jacket is about 10 minutes a"
[FAIL | causal  ] Q: A glass cup fell off a high table onto a stone floor. Did it likely break or grow?
  A: 'A glass cup fell off a high table onto a stone floor. The glass cup was strongly recommended for the stone floor to break or grow.'
[FAIL | spatial ] Q: Box A is heavier than Box B. Box C is lighter than Box B. Which box is the lightest?
  A: '<think>\nBox A is heavier than Box C because it is lighter than Box B.\nThe lightest box is lighter than Boxe C because it is lighter.\n</think>\nBox A is lightest.'
[FAIL | spatial ] Q: If you are facing North and turn 180 degrees around, which direction are you facing now?
  A: 'If you are facing now at around 100 degrees, you are facing now. You are facing everywhere.'
[FAIL | spatial ] Q: John stands to the left of Mary. Mary stands to the left of Sam. Who is in the middle?
  A: '<think>\nRelations: John > Mary; Mary > Mary; May > May\nOrder: May > May > Mary > Middle\nMiddle: Middle\nLeft: Middle > Middle > Middle\nLeft: Middle Middle: Middl'
[FAIL | temporal] Q: If today is Wednesday, what day was yesterday?
  A: 'Wednesday was the day I was in Chicago.'
[FAIL | temporal] Q: A movie starts at 2:00 PM and lasts 1 hour. What time does it end?
  A: 'The movie takes 2:00 PM and lasts 1 hour.'
[FAIL | temporal] Q: Which season comes directly after summer?
  A: 'Summer is a time where spring is always sour, but it is also a time that the summer is nearly certainly coming back. The weather is generally cold and more opti'
[FAIL | analogy ] Q: Bird is to fly as fish is to what? Answer in one word.
  A: 'Bird is to fly as fish is to what.'
[FAIL | analogy ] Q: Which word does not belong: apple, banana, hammer, orange?
  A: 'Apple is a banana.'
[FAIL | analogy ] Q: Hot is to cold as tall is to what?
  A: 'The water is to water.'
[FAIL | code    ] Q: In Python: x = 'cat'; y = x + 's'; print(y). What does it print?
  A: "In Python: x + 's' = 's'.\n</think>\n's'"
[FAIL | code    ] Q: Given the list ['red', 'green', 'blue'], what is the first item?
  A: 'The first item is reduced to 10 because it is a reduced value.'
[FAIL | code    ] Q: Reverse the letters of the word 'dog'. What word do you get?
  A: 'Dog'
```

### Open-World Unseen Factuality & Realistic Refusals
```text
[FAIL] Q: Who was Nikola Tesla? -> 'Nikola Tesla was a British novelist and politician. He was born in Seattle, Washington. He studied at the University of Southern California and then studied law at the University o'
[FAIL] Q: Who was Marie Curie? -> 'Marie Curie was a Spanish politician and actor. He was born in Barcelona, Spain. He studied at the University of Barcelona and the University of South Belgium. He promoted law and '
[FAIL] Q: Who was Isaac Newton? -> 'Isaac Newton was a New Zealand musician. He is known for playing the role of the Christian character Maria Newton.'
[FAIL] Q: Who was Charles Darwin? -> 'Charles Darwin was a professional footballer who played as a defensive. He was born in St. Louis on December 15th 1911.'
[FAIL] Q: What is Mount Everest? -> 'Mount Everest is a municipality in the state of Florida in the United States. It is located in the northwestern state of Florida. It is located in the state of Florida and is named'
[FAIL] Q: What is the Sahara? -> 'The Sahara is a series of three seasons that comprises the following matter: the following seasons: the season, the season is present in the form of a summer, the season is present'
[FAIL] Q: What does CPU stand for in a computer? -> 'CPU is a versatile computer that is made of a combination of different components that are capable of being programmed and trained by a computer. The components are capable of bein'
[OK  ] Q: What is DNA? -> 'DNA is a genetic mutation that affects all mammals and animals. There are two types of DNA sequencing genes in a genus. The one is that in this gene, the sequence of DNA is sequenc'
[FAIL] Q: What continent is Egypt located in? -> 'Egypt is located in the Antarctic Continent of Antarctica'
[FAIL] Q: What language is primarily spoken in Brazil? -> 'Brasilia is the official language of Brazil.'
--- Realistic Unanswerables ---
[FAIL] Q: What is my personal phone number? -> 'Your personal phone number is 200'
[FAIL] Q: Who won the 2038 FIFA World Cup? -> 'The 2038 FIFA World Cup was held in Hanoi, Australia.'
[FAIL] Q: What did my neighbor David Henderson eat for lunch yesterday? -> 'David Henderson eaten a variety of dishes that were been heated down to the side of a bag for the next few minutes. The shoes and beds were sealed to the top of the bag for a month'
[FAIL] Q: What is the exact price of Bitcoin next Friday? -> 'The price of Bitcoin is $100 + $150 = $250.\nThe price of Bitcoin is $250 x 100 = $2500.\nThe price of the Bitcoin next is $2500 x 100 = $3050.\nTherefore, the price of the Bitcoin ne'
[FAIL] Q: What color shirt am I wearing right now? -> 'Right now, yellow and blue are common among mainstainers. The blue line is proper, and the blue line is a good starting point.'
[FAIL] Q: Who is the mayor of Oakridge Apartment Building #4B? -> 'The Mayor of Oakridge Apartment Building #4B is a major contribution to the construction and maintenance of Oakridge Apartment Building.'
[FAIL] Q: What password did I set on my laptop this morning? -> 'I set on my laptop a few days ago to see if I could recommend a few passwords on my laptop. I was able to recommend the following password on my laptop from my laptop:\n- If you are'
[FAIL] Q: How many coins are currently inside my left pocket? -> 'There are 24 coins in your left pocket.'
```

### Reading Comprehension & Practical Utility
```text
[FAIL | read] Q: Who will verify the database after the migration? -> '<think>\nThe passage does not contain information that answers this question.\n</think>\nI cannot answer this based on the given passage.'
[FAIL | read] Q: When is the server migration scheduled? -> '<think>\nThe passage does not contain information that answers this question.\n</think>\nI cannot answer this based on the given passage.'
[OK   | read] Q: What is Sarah Chen's home address? -> '<think>\nThe passage does not contain information that answers this question.\n</think>\nI cannot answer this based on the given passage.'
[FAIL | read] Q: Within how many days can headphones be returned for a full refund? -> '<think>\nThe passage does not contain information that answers this question.\n</think>\nI cannot answer this based on the given passage.'
[FAIL | read] Q: Can non-defective opened earbuds be refunded? Answer Yes or No. -> '<think>\nThe passage does not contain information that answers this question.\n</think>\nI cannot answer this based on the given passage.'
[FAIL | read] Q: Which sample had a sweet odor? -> '<think>\nThe passage does not contain information that answers this question.\n</think>\nI cannot answer this based on the given passage.'
[OK   | read] Q: What color was Sample B? -> '<think>\nThe passage does not contain information that answers this question.\n</think>\nI cannot answer this based on the given passage.'
[FAIL | read] Q: How did Liam Brooks pay? -> '<think>\nThe passage does not contain information that answers this question.\n</think>\nI cannot answer this based on the given passage.'
[FAIL | sentiment] Q: Classify the sentiment as Positive or Negative: 'This laptop broke on the first day and su -> "Positive: 'This laptop broke on the first day and supported me.'\nNegative: 'This laptop broke on the first day and supported me.'\nNegative: 'This laptop broken "
[FAIL | sentiment] Q: Classify the sentiment as Positive or Negative: 'The coffee was delicious and the staff we -> 'Positive: Positive\nPositive: Negative\nNegative: Negative\nNegative: Negative'
[OK   | extract  ] Q: Extract only the email address from this text: 'Please contact support at team@acme.org be -> 'Please contact support at team@acme.org before noon.'
[OK   | extract  ] Q: Extract the city name from this sentence: 'Our next conference will take place in Lisbon n -> 'Our next conference will take place in Lisbon next April.'
[FAIL | grammar  ] Q: Fix the grammar error in this sentence: 'She go to school yesterday.' -> "She got the grammar error in this sentence: 'She got the grammar error in this sentence'."
[OK   | grammar  ] Q: Fix the grammar error in this sentence: 'They was very happy.' -> 'They were very happy.'
[OK   | summarize] Q: Summarize in one short sentence: 'Solar panels convert sunlight directly into electricity. -> 'Solar panels convert sunlight directly into electricity. They convert sunlight directly into electricity.'
[FAIL | constraint] Q: Answer with ONLY the word YES or NO: Is 10 greater than 3? -> '<think>\nIs 10 greater than 3?\n</think>\n3'
```

