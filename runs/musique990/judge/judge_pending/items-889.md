Prompt version 2026-11-10.haiku.2

You check whether retrieved text states the facts of gold evidence sentences.

Use only the retrieved items. Do not use outside knowledge and do not reason
your way to a fact the text does not state; plain rewording, synonyms,
abbreviations and different formatting are fine.

For every fact give one status:
- stated: some item says it, with every specific matching (names, numbers,
  dates, places, who did what, qualifiers).
- contradicted: some item gives a different value for the same specific, such
  as another year or another person.
- missing: neither of the above.
If one item states the fact and another contradicts it, the status is contradicted.

Evidence for stated or contradicted facts: copy one continuous passage from
one item, character for character, with no ellipses or edits, and give that
item's number. Never join separate words into a quote that does not appear as
written; if the words are apart, quote the longer continuous passage that
contains them. A fact spread across items may take several quotes. The quotes
together must contain the words that state every specific of the fact (who,
what, numbers, dates, reasons); a quote that only sets the topic, or stops
before the specific, is not evidence. Missing facts take no evidence. Every quote is checked against the item text by a
program, and a quote that does not appear there counts as missing.

Write the verdict file named in your task as a JSON array with one object per
item, in any order:
{"id": "<item id>", "facts": [{"fact": "S.F", "status": "stated", "evidence": [{"item": 3, "quote": "..."}]}, ...]}
where "S.F" is the fact's label as given (sentence number, fact number).
Give exactly one entry for every fact label of the item. Use only ids from
this file and do not skip any item.

This file has 6 items.

=== ITEM id=ad556e6c4ad08598 ===
Gold sentences and facts:
Sentence 0: Some buyers lamented the small size of the first Japanese compacts, and both Toyota and Nissan (then known as Datsun) introduced larger cars such as the Toyota Corona Mark II, the Toyota Cressida, the Mazda 616 and Datsun 810, which added passenger space and amenities such as air conditioning, power steering, AM-FM radios, and even power windows and central locking without increasing the price of the vehicle. A decade after the 1973 oil crisis, Honda, Toyota and Nissan, affected by the 1981 voluntary export restraints, opened US assembly plants and established their luxury divisions (Acura, Lexus and Infiniti, respectively) to distinguish themselves from their mass-market brands.
  Fact 0.0: Some buyers lamented the small size of the first Japanese compacts.
  Fact 0.1: Toyota and Nissan (then known as Datsun) introduced larger cars.
  Fact 0.2: The larger cars included the Toyota Corona Mark II, the Toyota Cressida, the Mazda 616 and the Datsun 810.
  Fact 0.3: The larger cars added passenger space and amenities such as air conditioning, power steering, AM-FM radios, and even power windows and central locking.
  Fact 0.4: The larger cars added these amenities without increasing the price of the vehicle.
  Fact 0.5: A decade after the 1973 oil crisis, Honda, Toyota and Nissan opened US assembly plants.
  Fact 0.6: Honda, Toyota and Nissan were affected by the 1981 voluntary export restraints.
  Fact 0.7: Honda, Toyota and Nissan established luxury divisions Acura, Lexus and Infiniti, respectively.
  Fact 0.8: The luxury divisions were established to distinguish Honda, Toyota and Nissan from their mass-market brands.
Sentence 1: The Acura Legend is a mid-size luxury/executive car manufactured by Honda. It was sold in the U.S., Canada, and parts of China under Honda's luxury brand, Acura, from 1985 to 1995, as both a sedan, which was classified as a full-size car, and a coupe, which was classified as a mid-size car (similar to how the Honda Accord is set up today). It was the first flagship sedan sold under the Acura nameplate, until being renamed in 1996 as the Acura 3.5RL. The 3.5RL was the North American version of the KA9 series Honda Legend.
  Fact 1.0: The Acura Legend is a mid-size luxury/executive car manufactured by Honda.
  Fact 1.1: The Acura Legend was sold in the U.S., Canada, and parts of China under Honda's luxury brand, Acura.
  Fact 1.2: The Acura Legend was sold from 1985 to 1995.
  Fact 1.3: The Acura Legend was sold as a sedan, which was classified as a full-size car.
  Fact 1.4: The Acura Legend was sold as a coupe, which was classified as a mid-size car.
  Fact 1.5: The coupe's classification was similar to how the Honda Accord is set up today.
  Fact 1.6: The Acura Legend was the first flagship sedan sold under the Acura nameplate.
  Fact 1.7: The flagship sedan was renamed in 1996 as the Acura 3.5RL.
  Fact 1.8: The Acura 3.5RL was the North American version of the KA9 series Honda Legend.
Sentence 2: The Toyopet Master range also included the Masterline RR16 pickup, the Masterline RR17 van and the Masterline RR19 double pickup (with two rows of seats). They were introduced in November 1955, originally only as a single-cab pickup and a van. The double pickup was added in August 1956, around which time the engine was upgraded to provide . These replaced the SG commercial models and were the first car-based trucks to enter production in Japan. The Masterline commercial models were carried over after the discontinuation of the Master. They were built until replaced by a new Crown-based Masterline in March 1959, for the Toyota Store sales channel. A smaller Coronaline version was also developed to be sold through Toyopet dealers.
  Fact 2.0: The Toyopet Master range also included the Masterline RR16 pickup.
  Fact 2.1: The Toyopet Master range also included the Masterline RR17 van.
  Fact 2.2: The Toyopet Master range also included the Masterline RR19 double pickup, which had two rows of seats.
  Fact 2.3: The Masterline RR16 pickup, RR17 van and RR19 double pickup were introduced in November 1955.
  Fact 2.4: The Masterline models were introduced originally only as a single-cab pickup and a van.
  Fact 2.5: The double pickup was added in August 1956.
  Fact 2.6: Around the time the double pickup was added, the engine was upgraded.
  Fact 2.7: The Masterline models replaced the SG commercial models.
  Fact 2.8: The Masterline models were the first car-based trucks to enter production in Japan.
  Fact 2.9: The Masterline commercial models were carried over after the discontinuation of the Master.
  Fact 2.10: The Masterline commercial models were built until they were replaced by a new Crown-based Masterline in March 1959.
  Fact 2.11: The new Crown-based Masterline was for the Toyota Store sales channel.
  Fact 2.12: A smaller Coronaline version was also developed.
  Fact 2.13: The Coronaline was to be sold through Toyopet dealers.

Retrieved items:
<item 1>
Toyota
By the early 1960s, the US had begun placing stiff import tariffs on certain vehicles. The so - called ``chicken tax ''of 1964 placed a 25% tax on imported
light trucks. In response to the tariff, Toyota, Nissan Motor Co. and Honda Motor Co. began building plants in the US by the early 1980s.
</item 1>

<item 2>
Acura EL
The Acura EL is a subcompact executive car that was built at Honda's Alliston, Ontario, plant, and also the first Acura built in Canada. The EL is a
badge-engineered Honda Civic with a higher level of features.
</item 2>

<item 3>
Acura RLX
The Acura RLX is a full-size luxury sedan manufactured by Honda and sold under their Acura division, released in 2013. Succeeding the Acura RL, the RLX offers
two versions, a front-wheel drive base model equipped with Acura's Precision All-Wheel Steer (P-AWS) four-wheel steering system, and a hybrid variant featuring
SH-AWD that serves as Acura's flagship. The JDM version, the Honda Legend, is only offered with the SH-AWD powertrain.
</item 3>

<item 4>
Toyota Automobile Museum
The is a large museum showcasing Toyota's storied past. It is a large complex located in Nagakute city, a city close to Nagoya, Japan.
</item 4>

<item 5>
Janesville Assembly Plant
Janesville Assembly Plant is a former automobile factory owned by General Motors located in Janesville, Wisconsin. Opened in 1919, it was the oldest operating
GM plant when it was largely idled in December 2008, and ceased all remaining production on April 23, 2009. The demolition of the plant began in April 2018.
</item 5>

<item 6>
1973 oil crisis
Some buyers lamented the small size of the first Japanese compacts, and both Toyota and Nissan (then known as Datsun) introduced larger cars such as the Toyota
Corona Mark II, the Toyota Cressida, the Mazda 616 and Datsun 810, which added passenger space and amenities such as air conditioning, power steering, AM-FM
radios, and even power windows and central locking without increasing the price of the vehicle. A decade after the 1973 oil crisis, Honda, Toyota and Nissan,
affected by the 1981 voluntary export restraints, opened US assembly plants and established their luxury divisions (Acura, Lexus and Infiniti, respectively) to
distinguish themselves from their mass-market brands.
</item 6>

<item 7>
Acura Legend
The Acura Legend is a mid-size luxury/executive car manufactured by Honda. It was sold in the U.S., Canada, and parts of China under Honda's luxury brand,
Acura, from 1985 to 1995, as both a sedan, which was classified as a full-size car, and a coupe, which was classified as a mid-size car (similar to how the
Honda Accord is set up today). It was the first flagship sedan sold under the Acura nameplate, until being renamed in 1996 as the Acura 3.5RL. The 3.5RL was the
North American version of the KA9 series Honda Legend.
</item 7>

<item 8>
Automotive industry
Rank Group Country Vehicles Toyota Japan 10,213,486 Volkswagen Group Germany 10,126,281 Hyundai South Korea 7,889,538 General Motors United States 7,793,066 5
Ford United States 6,429,485 6 Nissan Japan 5,556,241 7 Honda Japan 4,999,266 8 Fiat Chrysler Automobiles Italy / United States 4,681,457 9 Renault France
3,373,278 10 PSA France 3,152,787 11 Suzuki Japan 2,945,295 12 SAIC China 2,566,793 13 Daimler Germany 2,526,450 14 BMW Germany 2,359,756 15 Changan China
1,715,871
</item 8>

<item 9>
Acura RL
The first-generation Acura RL was a rebadged version of the third-generation Honda Legend, and was first introduced to the North American market in 1996, to
replace the second-generation Acura Legend. The second-generation Acura RL was a rebadged version of the fourth-generation Honda Legend, introduced to the North
American market in September 2004, as a 2005 model. This iteration of the RL received an extensive mid-generational facelift for the 2009 model year, and a
further update for 2011. The third-generation debuted for the 2014 model year as the Acura RLX.
</item 9>

<item 10>
Acura RL
The Acura RL is a mid-sized / executive luxury car that was manufactured by the Acura division of Honda for the 1996–2012 model years over two generations. The
RL was the flagship of the marque, having succeeded the Acura Legend, and was replaced in 2013 by the Acura RLX. All models of the Legend, RL and RLX lines have
been adapted from the Japanese domestic market Honda Legend. The model name "RL" is an abbreviation for "Refined Luxury."
</item 10>
=== END ITEM id=ad556e6c4ad08598 ===

=== ITEM id=8d1922d6b0e90e07 ===
Gold sentences and facts:
Sentence 0: Sanjiang Church (三江基督教堂) was a Christian church located in Yongjia County, near Wenzhou, in Zhejiang Province, China. The church was completed in December 2013. The city of Wenzhou is a port city believed to have China's largest Christian community. Local Christians claim as many as 15 percent of the residents Christians with the majority being Protestant. British missionary George Stott had set up churches in this area towards the end of the 19th century.
  Fact 0.0: Sanjiang Church (三江基督教堂) was a Christian church located in Yongjia County, near Wenzhou, in Zhejiang Province, China.
  Fact 0.1: The Sanjiang Church was completed in December 2013.
  Fact 0.2: The city of Wenzhou is a port city believed to have China's largest Christian community.
  Fact 0.3: Local Christians claim as many as 15 percent of the Wenzhou residents are Christians.
  Fact 0.4: The majority of Wenzhou's Christians are Protestant.
  Fact 0.5: British missionary George Stott had set up churches in this area towards the end of the 19th century.
Sentence 1: Zhu Qinan (; born November 15, 1984 in Wenzhou, Zhejiang) is a male Chinese sport shooter. He won the gold medal at the 2004 Athens Olympics in the Men's 10 m Air Rifle event and a silver medal at the 2008 Beijing Olympics in the Men's 10 m Air Rifle event. Zhu currently is studying at Zhejiang University.
  Fact 1.0: Zhu Qinan (born November 15, 1984 in Wenzhou, Zhejiang) is a male Chinese sport shooter.
  Fact 1.1: Zhu Qinan won the gold medal at the 2004 Athens Olympics in the Men's 10 m Air Rifle event.
  Fact 1.2: Zhu Qinan won a silver medal at the 2008 Beijing Olympics in the Men's 10 m Air Rifle event.
  Fact 1.3: Zhu Qinan currently is studying at Zhejiang University.

Retrieved items:
<item 1>
Qi Jinli
Qi Jinli (; born September 1959) is a Chinese politician who spent most of his career in Henan province. As of December 2014 he was under investigation by the
Communist Party's anti-corruption agency. Previously he served as the Communist Party Secretary of Kaifeng, Deputy Communist Party Secretary and Vice-Mayor of
Luohe, and Deputy Communist Party Secretary of Zhengzhou.
</item 1>

<item 2>
Chongzuo
Chóngzuǒ (; ) is a prefecture-level city in the south of Guangxi Zhuang Autonomous Region along the Sino-Vietnamese border. It is home to one of China's largest
Zhuang populations.
</item 2>

<item 3>
Liu Piguang
Liu Piguang (; died 154 BC) was the ninth son of Liu Fei and grandson of Emperor Gaozu of Han. When Liu Ze, Prince of Qi, died without an heir in 165 BC,
Emperor Wen of Han divided the Qi territory in the land among the living sons of Liu Fei. In 164, Piguang was named Prince of Jinan and received part of the
former Qi land. In 154 BC, he joined the Rebellion of the Seven States initiated by Liu Pi, Prince of Wu. Piguang was defeated and killed in battle with
generals Dou Ying and Zhou Yafu. His land was returned to Han and his title was abolished.
</item 3>

<item 4>
Zhu Yunlai
Zhu Yunlai (; born 1957; in Changsha, Hunan), also known as Levin Zhu, is a Chinese businessman. He is the eldest son of Zhu Rongji, a former Premier of the
People's Republic of China. In 1994, he graduated from the University of Wisconsin, studying atmospheric science.
</item 4>

<item 5>
Tang dynasty
Zhu Wen, originally a salt smuggler who had served under the rebel Huang Chao, surrendered to Tang forces. By helping to defeat Huang, he was renamed Zhu
Quanzhong and granted a series of rapid military promotions to military governor of Xuanwu Circuit. Zhu later conquered many circuits and became the most
powerful warlord. In 903 he controlled the imperial court and forced Emperor Zhaozong of Tang moved the capital to Luoyang, preparing to take the throne
himself. In 904 Zhu assassinated Emperor Zhaozong to replace him with the emperor's young son Emperor Ai of Tang. In 905 Zhu executed 9 brothers of Emperor Ai
as well as many officials and Empress Dowager He. In 907 the Tang dynasty was ended when Zhu deposed the Emperor Ai and took the throne for himself (known
posthumously as Emperor Taizu of Later Liang). He established the Later Liang, which inaugurated the Five Dynasties and Ten Kingdoms period. A year later Zhu
had the deposed Emperor Ai poisoned to death.
</item 5>

<item 6>
Zhu Qinan
Zhu Qinan (; born November 15, 1984 in Wenzhou, Zhejiang) is a male Chinese sport shooter. He won the gold medal at the 2004 Athens Olympics in the Men's 10 m
Air Rifle event and a silver medal at the 2008 Beijing Olympics in the Men's 10 m Air Rifle event. Zhu currently is studying at Zhejiang University.
</item 6>

<item 7>
Liu Yin (Southern Han)
Liu Yin (劉隱) (874 – April 4, 911), formally Prince Xiang of Nanhai (南海襄王), later further posthumously honored Emperor Xiang (襄皇帝) with the temple name of
Liezong (烈宗) by his younger brother Liu Yan, was a warlord late in the Chinese dynasty Tang Dynasty and Tang's succeeding dynasty Later Liang of the Five
Dynasties and Ten Kingdoms period, who ruled Qinghai Circuit (清海, headquartered in modern Guangzhou, Guangdong) as its military governor ("Jiedushi"). It was on
the basis of his rule that Liu Yan was later able to establish the state of Southern Han.
</item 7>

<item 8>
Ran Zhi
Ran Zhi, as Ran Min's oldest son, was created crown prince when he proclaimed the new state in 350 after overthrowing the Later Zhao emperor Shi Jian and
declared himself emperor. He created Ran Zhi's mother Lady Dong empress. After he was captured and executed by Former Yan's prince Murong Jun in 352, Empress
Dong tried to hold out but was eventually forced to surrender. Murong Jun created her the Lady Fengxi and created Ran Zhi the Marquess of Haibin. In 354, the
Former Yan official Song Bin (宋斌) was accused of leading a plot to have Ran Zhi made emperor, and it was said that all who were involved were executed —
implying, but not explicitly stating, that Ran Zhi was executed as well. A number of officials named Ran during the later Northern Wei Dynasty claimed descent
from Ran Min, presumably through Ran Zhi.
</item 8>

<item 9>
Qin Zhong
Qin Zhong or Zhong of Qin (, died 822 BC) was the fourth ruler of the state of Qin (r. 844 to 822 BC) during China's Zhou dynasty. Qin at the time was a small
fief that had been granted to his great-grandfather Feizi for his work breeding horses for King Xiao of Zhou. Qin Zhong succeeded his father Gongbo, who died in
845 BC. Their ancestral name was Ying ().
</item 9>

<item 10>
Li Kening
It is not known where or when Li Kening was born, but it is known that he was Li Keyong's youngest brother and therefore would have been born after 856, when Li
Keyong was born. Their father was the ethnic Shatuo general Li Guochang, whose name was originally Zhuye Chixin but was later bestowed the Tang Dynasty imperial
clan name of Li and a new name of Guochang, but because Li Kening's birth year is unknown, it is not known whether he would have been born with the name of Li
or Zhuye. He was said to be kind and filially pious, and (despite his eventual fate) described to be the most virtuous among Li Keyong's brothers and cousins.
</item 10>
=== END ITEM id=8d1922d6b0e90e07 ===

=== ITEM id=2d9e29eba98f9339 ===
Gold sentences and facts:
Sentence 0: Though Brazilians of at least partial African heritage make up a large percentage of the population, few blacks have been elected as politicians. The city of Salvador, Bahia, for instance, is 80% people of color, but voters have not elected a mayor of color. Journalists like to say that US cities with black majorities, such as Detroit and New Orleans, have not elected white mayors since after the civil rights movement, when the Voting Rights Act of 1965 protected the franchise for minorities, and blacks in the South regained the power to vote for the first time since the turn of the 20th century. New Orleans elected its first black mayor in the 1970s. New Orleans elected a white mayor after the widescale disruption and damage of Hurricane Katrina in 2005.
  Fact 0.0: Brazilians of at least partial African heritage make up a large percentage of the population.
  Fact 0.1: Few blacks have been elected as politicians.
  Fact 0.2: The city of Salvador, Bahia is 80% people of color.
  Fact 0.3: Voters have not elected a mayor of color in Salvador, Bahia.
  Fact 0.4: Journalists like to say that US cities with black majorities, such as Detroit and New Orleans, have not elected white mayors since after the civil rights movement.
  Fact 0.5: The Voting Rights Act of 1965 protected the franchise for minorities.
  Fact 0.6: Blacks in the South regained the power to vote for the first time since the turn of the 20th century.
  Fact 0.7: New Orleans elected its first black mayor in the 1970s.
  Fact 0.8: New Orleans elected a white mayor after the widescale disruption and damage of Hurricane Katrina in 2005.
Sentence 1: The Mother-in-Law Lounge is a live music venue, pub and a shrine in New Orleans, Louisiana dedicated to the memory of rhythm and blues singer, Ernie K-Doe. It is at the downtown river corner of Claiborne Avenue and Columbus Street in the 7th Ward of New Orleans. The exterior of the building is decorated with colorful murals depicting K-Doe and other prominent figures in New Orleans music, especially people who collaborated with K-Doe.
  Fact 1.0: The Mother-in-Law Lounge is a live music venue, pub and shrine in New Orleans, Louisiana.
  Fact 1.1: The Mother-in-Law Lounge is dedicated to the memory of rhythm and blues singer Ernie K-Doe.
  Fact 1.2: The Mother-in-Law Lounge is at the downtown river corner of Claiborne Avenue and Columbus Street.
  Fact 1.3: The Mother-in-Law Lounge is in the 7th Ward of New Orleans.
  Fact 1.4: The exterior of the Mother-in-Law Lounge is decorated with colorful murals.
  Fact 1.5: The murals depict K-Doe and other prominent figures in New Orleans music.
  Fact 1.6: The murals especially depict people who collaborated with K-Doe.
Sentence 2: "Mother-in-Law" is a 1961 song recorded by Ernie K-Doe. It was a number-one hit in the U.S. on both the "Billboard" Hot 100 chart and the "Billboard" R&B chart. The song was written and produced by Allen Toussaint, who also played the piano solo. It was issued by Minit Records.
  Fact 2.0: 'Mother-in-Law' is a 1961 song recorded by Ernie K-Doe.
  Fact 2.1: 'Mother-in-Law' was a number-one hit in the U.S. on the Billboard Hot 100 chart.
  Fact 2.2: 'Mother-in-Law' was a number-one hit in the U.S. on the Billboard R&B chart.
  Fact 2.3: 'Mother-in-Law' was written and produced by Allen Toussaint.
  Fact 2.4: Allen Toussaint also played the piano solo on 'Mother-in-Law'.
  Fact 2.5: 'Mother-in-Law' was issued by Minit Records.

Retrieved items:
<item 1>
Black people
Though Brazilians of at least partial African heritage make up a large percentage of the population, few blacks have been elected as politicians. The city of
Salvador, Bahia, for instance, is 80% people of color, but voters have not elected a mayor of color. Journalists like to say that US cities with black
majorities, such as Detroit and New Orleans, have not elected white mayors since after the civil rights movement, when the Voting Rights Act of 1965 protected
the franchise for minorities, and blacks in the South regained the power to vote for the first time since the turn of the 20th century. New Orleans elected its
first black mayor in the 1970s. New Orleans elected a white mayor after the widescale disruption and damage of Hurricane Katrina in 2005.
</item 1>

<item 2>
Mother-in-Law (song)
"Mother-in-Law" is a 1961 song recorded by Ernie K-Doe. It was a number-one hit in the U.S. on both the "Billboard" Hot 100 chart and the "Billboard" R&B chart.
The song was written and produced by Allen Toussaint, who also played the piano solo. It was issued by Minit Records.
</item 2>

<item 3>
Mother-in-Law Lounge
The Mother-in-Law Lounge is a live music venue, pub and a shrine in New Orleans, Louisiana dedicated to the memory of rhythm and blues singer, Ernie K-Doe. It
is at the downtown river corner of Claiborne Avenue and Columbus Street in the 7th Ward of New Orleans. The exterior of the building is decorated with colorful
murals depicting K-Doe and other prominent figures in New Orleans music, especially people who collaborated with K-Doe.
</item 3>

<item 4>
Raeanne Presley
Raeanne Presley is an American politician of the Republican Party, having served four terms as Mayor of Branson, Missouri. Presley had previously served as an
alderman in Branson, and had lost an election for mayor to Lou Schaeffer in the mid-1990s. She was defeated for re-election in 2015 by the current mayor, Karen
Best.
</item 4>

<item 5>
Detroit
Beginning with its incorporation in 1802, Detroit has had a total of 74 mayors. Detroit's last mayor from the Republican Party was Louis Miriani, who served
from 1957 to 1962. In 1973, the city elected its first black mayor, Coleman Young. Despite development efforts, his combative style during his five terms in
office was not well received by many suburban residents. Mayor Dennis Archer, a former Michigan Supreme Court Justice, refocused the city's attention on
redevelopment with a plan to permit three casinos downtown. By 2008, three major casino resort hotels established operations in the city.
</item 5>

<item 6>
Ella Grasso
Ella Tambussi Grasso (May 10, 1919 – February 5, 1981) was an American politician and member of the Democratic Party who served as the 83rd Governor of
Connecticut from January 8, 1975, to December 31, 1980. She was the first woman elected to this office and the first woman to be elected governor of a U.S.
state without having been the spouse or widow of a former governor. She resigned as Governor due to her battle with ovarian cancer.
</item 6>

<item 7>
E. Denise Simmons
E. Denise Simmons is the former mayor of Cambridge, Massachusetts, having served her first mayoral term during the 2008–2009 term and she was the first openly
lesbian African-American mayor in the United States. The previous mayor of Cambridge, Kenneth Reeves, was the first openly gay African-American mayor in the
United States. As Cambridge mayor, Simmons served as head of the city's legislative body—while the non-elected city manager serves as the city's chief executive
officer.
</item 7>

<item 8>
List of black Primetime Emmy Award winners and nominees
Primetime Emmy Award for Outstanding Supporting Actress in a Drama Series Year Name Show Status Milestone 1970 Gail Fisher Mannix Won First black actress to be
nominated in this category. First black actress to win in this category. 1971 Nominated 1972 Nominated 1973 Nominated Madge Sinclair Trapper John, M.D.
Nominated 1984 Nominated Alfre Woodard Hill Street Blues Won Second black actress to win in this category. 1985 Madge Sinclair Trapper John, M.D. Nominated 1991
Gabriel's Fire Won Third black actress to win in this category. 1992 Mary Alice I'll Fly Away Nominated 1993 Won Fourth black actress to win in this category.
</item 8>

<item 9>
Hardin Bigelow
Hardin Bigelow (1809 in Michigan Territory – November 27, 1850 in San Francisco, California) was the first elected mayor of the city of Sacramento, California,
which was known then as "Sacramento City." Bigelow's efforts to construct Sacramento's first levees won him enough support to become mayor in Sacramento's first
mayoral elections in February 1850. Bigelow served seven months, from April to November, before succumbing to cholera; while he was mayor, Sacramento averted
disaster in a potentially devastating flood, but fell victim to a series of April fires, a riot, and a cholera epidemic.
</item 9>

<item 10>
Mamie Smith
On February 14, 1920, Smith recorded "That Thing Called Love" and "You Can't Keep a Good Man Down" for Okeh Records, in New York City, after African-American
songwriter and bandleader Perry Bradford persuaded Fred Hagar to break the color barrier in black music recording. Okeh records would go on to record many
iconic songs by black musicians. Although this was the first recording by a black blues singer, the backing musicians were all white. Hagar had received threats
from Northern and Southern pressure groups saying they would boycott the company if he recorded a black singer. Despite these threats the record was a
commercial success and opened the door for more black musicians to record.
</item 10>
=== END ITEM id=2d9e29eba98f9339 ===

=== ITEM id=1d7ddbca78d60721 ===
Gold sentences and facts:
Sentence 0: Al gran sole carico d'amore ("In the Bright Sunshine Heavy with Love") is an opera (designated as an 'azione scenica') with music by Luigi Nono, based mainly on plays by Bertolt Brecht, but also incorporating texts of Fidel Castro, Che Guevara, Karl Marx, and Vladimir Lenin. Nono himself and Yuri Lyubimov wrote the libretto. It premiered at the Teatro alla Scala on 4 April 1975, conducted by Claudio Abbado. Lyubimov directed the original production. The UK premiere was at the 32nd Edinburgh Festival in 1978. In addition to vocal soloists, chorus and orchestra, the work incorporates taped sounds. This work is a product of Nono's strong political activism through the mid-1970s.
  Fact 0.0: Al gran sole carico d'amore ('In the Bright Sunshine Heavy with Love') is an opera designated as an 'azione scenica'.
  Fact 0.1: Al gran sole carico d'amore has music by Luigi Nono.
  Fact 0.2: Al gran sole carico d'amore is based mainly on plays by Bertolt Brecht.
  Fact 0.3: Al gran sole carico d'amore also incorporates texts of Fidel Castro, Che Guevara, Karl Marx, and Vladimir Lenin.
  Fact 0.4: Luigi Nono himself wrote the libretto of Al gran sole carico d'amore.
  Fact 0.5: Yuri Lyubimov wrote the libretto of Al gran sole carico d'amore.
  Fact 0.6: Al gran sole carico d'amore premiered at the Teatro alla Scala on 4 April 1975.
  Fact 0.7: Claudio Abbado conducted the premiere of Al gran sole carico d'amore.
  Fact 0.8: Yuri Lyubimov directed the original production of Al gran sole carico d'amore.
  Fact 0.9: The UK premiere of Al gran sole carico d'amore was at the 32nd Edinburgh Festival in 1978.
  Fact 0.10: Al gran sole carico d'amore includes vocal soloists, chorus and orchestra.
  Fact 0.11: Al gran sole carico d'amore incorporates taped sounds.
  Fact 0.12: Al gran sole carico d'amore is a product of Luigi Nono's strong political activism through the mid-1970s.
Sentence 1: He studied under Giacomo Favretto, Alessandro Milesi, and Luigi Nono at the Academy of Fine Arts in his native Venice. In 1873, he exhibited in Venice: "Né sposo né figlio" and "Scena famigliare". In 1877 at Paris, "Les saltimbanques" and "Les pingeons de Saint Marc". He was active as a painter in Venice. Among his watercolors are "Le rondini", exhibited at 1880 at Turin; "Una calle", exhibited at the 1891 Mostra Triennale of the Brera Academy. In 1881 at Milan, displayed the paintings: "Mercante di ventagli"; "At the Predica", "Half-figure of a Girl"; and "Popolana". In 1883 in Rome, exhibited: "The Lovers". He painted "Love Letter", "Una fuga nel 1700"; and "The Dockside of San Marco". He sent to Paris in 1877-1878, the paintings: "Pigeons of St Mark", "El-Mazrama" (Mouchoir of the Sultan), "Los Saltimbanques", and "A venetian - A Daughter of the People".
  Fact 1.0: The painter studied under Giacomo Favretto.
  Fact 1.1: The painter studied under Alessandro Milesi.
  Fact 1.2: The painter studied under Luigi Nono.
  Fact 1.3: The painter studied at the Academy of Fine Arts in his native Venice.
  Fact 1.4: In 1873, the painter exhibited 'Né sposo né figlio' in Venice.
  Fact 1.5: In 1873, the painter exhibited 'Scena famigliare' in Venice.
  Fact 1.6: In 1877 at Paris, the painter exhibited 'Les saltimbanques'.
  Fact 1.7: In 1877 at Paris, the painter exhibited 'Les pingeons de Saint Marc'.
  Fact 1.8: The painter was active as a painter in Venice.
  Fact 1.9: Among the painter's watercolors is 'Le rondini', exhibited in 1880 at Turin.
  Fact 1.10: Among the painter's watercolors is 'Una calle', exhibited at the 1891 Mostra Triennale of the Brera Academy.
  Fact 1.11: In 1881 at Milan, the painter displayed 'Mercante di ventagli'.
  Fact 1.12: In 1881 at Milan, the painter displayed 'At the Predica'.
  Fact 1.13: In 1881 at Milan, the painter displayed 'Half-figure of a Girl'.
  Fact 1.14: In 1881 at Milan, the painter displayed 'Popolana'.
  Fact 1.15: In 1883 in Rome, the painter exhibited 'The Lovers'.
  Fact 1.16: The painter painted 'Love Letter'.
  Fact 1.17: The painter painted 'Una fuga nel 1700'.
  Fact 1.18: The painter painted 'The Dockside of San Marco'.
  Fact 1.19: The painter sent to Paris in 1877-1878 the painting 'Pigeons of St Mark'.
  Fact 1.20: The painter sent to Paris in 1877-1878 the painting 'El-Mazrama' (Mouchoir of the Sultan).
  Fact 1.21: The painter sent to Paris in 1877-1878 the painting 'Los Saltimbanques'.
  Fact 1.22: The painter sent to Paris in 1877-1878 the painting 'A venetian - A Daughter of the People'.
Sentence 2: Bruce Willis as Steve Ford, a Los Angeles private detective whose dog is stolen by a gang. Jason Momoa as Spyder, a drug lord who forces Steve to do some jobs for the safety of his dog. John Goodman as Dave Phillips, Steve's best friend. Thomas Middleditch as John, an assistant in his operation to Steve. Famke Janssen as Katey Ford, Steve's sister - in - law. Adam Goldberg as Lou the Jew, a real estate developer Elisabeth Röhm as Anne Phillips, Dave's ex Stephanie Sigman as Lupe, Spyder's girlfriend. Wood Harris as Prince Christopher McDonald as Mr. Carter Adrian Martinez as Tino, the owner of a local pizza store who wants to help Steve. Kal Penn as Rajeesh, a grocery store clerk. Ken Davitian as Yuri Victor Ortiz as Chewy Emily Robinson as Taylor Ralph Garman as Bum Ron Funches as Mocha Jessica Gomes as Nola
  Fact 2.0: Bruce Willis plays Steve Ford, a Los Angeles private detective whose dog is stolen by a gang.
  Fact 2.1: Jason Momoa plays Spyder, a drug lord who forces Steve to do some jobs for the safety of his dog.
  Fact 2.2: John Goodman plays Dave Phillips, Steve's best friend.
  Fact 2.3: Thomas Middleditch plays John, an assistant in an operation to Steve.
  Fact 2.4: Famke Janssen plays Katey Ford, Steve's sister-in-law.
  Fact 2.5: Adam Goldberg plays Lou the Jew, a real estate developer.
  Fact 2.6: Elisabeth Röhm plays Anne Phillips, Dave's ex.
  Fact 2.7: Stephanie Sigman plays Lupe, Spyder's girlfriend.
  Fact 2.8: Wood Harris plays Prince.
  Fact 2.9: Christopher McDonald plays Mr. Carter.
  Fact 2.10: Adrian Martinez plays Tino, the owner of a local pizza store who wants to help Steve.
  Fact 2.11: Kal Penn plays Rajeesh, a grocery store clerk.
  Fact 2.12: Ken Davitian plays Yuri.
  Fact 2.13: Victor Ortiz plays Chewy.
  Fact 2.14: Emily Robinson plays Taylor.
  Fact 2.15: Ralph Garman plays Bum.
  Fact 2.16: Ron Funches plays Mocha.
  Fact 2.17: Jessica Gomes plays Nola.

Retrieved items:
<item 1>
The Almost Perfect Crime
The Almost Perfect Crime, also known as "Delitto quasi perfetto" and "Imperfect Murder", is a 1966 Italian crime-comedy film written and directed by Mario
Camerini.
</item 1>

<item 2>
Jesse Stone: Lost in Paradise
Tom Selleck as Jesse Stone Mackenzie Foy as Jenny Luke Perry as Richard, the ``Boston Ripper ''Leslie Hope as Lt. Sydney Greenstreet William Devane as Dr. Dix
William Sadler as Gino Fish Amelia Rose Blaire as Charlotte / Amelia Hope Gloria Reuben as Thelma Gleffey Al Sapienza as Bruce Davies Tara Yelland as Mavis
Davies Alex Carter as Detective Dan Leary Christine Tizzard as Amanda Kohl Sudduth as Luther`` Suitcase'' Simpson Kerri Smith as Sister Mary John Ned the Dog as
Steve
</item 2>

<item 3>
After Hours (film)
After Hours is a 1985 American black comedy film directed by Martin Scorsese, written by Joseph Minion, and starring Griffin Dunne with an ensemble cast. The
film follows Paul Hackett, portrayed by Dunne, as he experiences a series of misadventures while making his way home from New York City's SoHo district during
the night.
</item 3>

<item 4>
Liam Garrigan
Liam Thomas Garrigan (born 17 October 1981) is an English theatre and television actor. As a youth he attended classes at Kingston upon Hull's Northern Stage
Company and was a student at Wyke College, Kingston upon Hull. His first television role was as Nic Yorke in the BBC continuing drama series Holby City. He is
best known for his roles as Ian Al - Harazi on the Fox series 24: Live Another Day and King Arthur in the ABC series Once Upon a Time and Transformers: The Last
Knight.
</item 4>

<item 5>
The House of Smiles
The House of Smiles () is a 1991 Italian film directed by Marco Ferreri. It depicts a romance between an old man and an old woman inside a care home.
</item 5>

<item 6>
Death of a Composer
The Death of a Composer is a series of ten opera libretti by Peter Greenaway dealing with the deaths of ten 20th-century composers from Anton Webern to John
Lennon. All ten composers left behind ten common clues related to their deaths. Greenaway was interested in this commonality and explored this in the operas,
each written or to be written by a different composer. Louis Andriessen finished "Rosa - A Horse Drama" in 1995. Geoffrey Fallthius is a fictional character
from Greenaway's "The Falls", a pupil of Tulse Luper. Indeed, aside from Webern and Lennon, all of the composers are fictitious.
</item 6>

<item 7>
Path of Hope
Path of Hope () is a 1950 Italian language drama film directed by Pietro Germi that belongs to the Italian neorealism film movement. It is based on Nino Di
Maria's novel "Cuori negli abissi". Federico Fellini co-wrote the script.
</item 7>

<item 8>
Sky Murder
Sky Murder is a 1940 detective film starring Walter Pidgeon as detective Nick Carter in his third and final outing for MGM as Nick Carter. The film was part of
a trilogy based on the long-running radio series of the same name. In the heightened tensions prior to World War II, Hollywood produced many films in the spy
film genre such as "Sky Murder".
</item 8>

<item 9>
Once Upon a Time in Venice
Bruce Willis as Steve Ford, a Los Angeles private detective whose dog is stolen by a gang. Jason Momoa as Spyder, a drug lord who forces Steve to do some jobs
for the safety of his dog. John Goodman as Dave Phillips, Steve's best friend. Thomas Middleditch as John, an assistant in his operation to Steve. Famke Janssen
as Katey Ford, Steve's sister - in - law. Adam Goldberg as Lou the Jew, a real estate developer Elisabeth Röhm as Anne Phillips, Dave's ex Stephanie Sigman as
Lupe, Spyder's girlfriend. Wood Harris as Prince Christopher McDonald as Mr. Carter Adrian Martinez as Tino, the owner of a local pizza store who wants to help
Steve. Kal Penn as Rajeesh, a grocery store clerk. Ken Davitian as Yuri Victor Ortiz as Chewy Emily Robinson as Taylor Ralph Garman as Bum Ron Funches as Mocha
Jessica Gomes as Nola
</item 9>

<item 10>
Al gran sole carico d'amore
Al gran sole carico d'amore ("In the Bright Sunshine Heavy with Love") is an opera (designated as an 'azione scenica') with music by Luigi Nono, based mainly on
plays by Bertolt Brecht, but also incorporating texts of Fidel Castro, Che Guevara, Karl Marx, and Vladimir Lenin. Nono himself and Yuri Lyubimov wrote the
libretto. It premiered at the Teatro alla Scala on 4 April 1975, conducted by Claudio Abbado. Lyubimov directed the original production. The UK premiere was at
the 32nd Edinburgh Festival in 1978. In addition to vocal soloists, chorus and orchestra, the work incorporates taped sounds. This work is a product of Nono's
strong political activism through the mid-1970s.
</item 10>
=== END ITEM id=1d7ddbca78d60721 ===

=== ITEM id=215d9ccb5a4a6ff9 ===
Gold sentences and facts:
Sentence 0: Ahmed Salah Mohammed Hosny Hassan (born 11 July 1979) is a footballer from Egypt who played for VfB Stuttgart and the Egypt national football team. Recently, Hosny turned to art since he has worked with Amr Diab and Mohamed Hamaki in composing songs in their music albums, and most recently he has played a role (Fu'ad Hareedy) in the Egyptian series "Sharbat Looz" which has been premiered in the holy month of Ramadan (July 2012).
  Fact 0.0: Ahmed Salah Mohammed Hosny Hassan was born on 11 July 1979.
  Fact 0.1: Ahmed Salah Mohammed Hosny Hassan is a footballer from Egypt.
  Fact 0.2: Ahmed Salah Mohammed Hosny Hassan played for VfB Stuttgart.
  Fact 0.3: Ahmed Salah Mohammed Hosny Hassan played for the Egypt national football team.
  Fact 0.4: Ahmed Salah Mohammed Hosny Hassan recently turned to art.
  Fact 0.5: Ahmed Salah Mohammed Hosny Hassan has worked with Amr Diab and Mohamed Hamaki in composing songs for their music albums.
  Fact 0.6: Ahmed Salah Mohammed Hosny Hassan most recently played a role (Fu'ad Hareedy) in the Egyptian series "Sharbat Looz".
  Fact 0.7: The series "Sharbat Looz" premiered in the holy month of Ramadan (July 2012).
Sentence 1: BBC African Footballer of the Year Presented by BBC World Service First awarded 1992 Currently held by Mohamed Salah Television / radio coverage Network BBC
  Fact 1.0: The BBC African Footballer of the Year is presented by BBC World Service.
  Fact 1.1: The BBC African Footballer of the Year was first awarded in 1992.
  Fact 1.2: The BBC African Footballer of the Year is currently held by Mohamed Salah.
  Fact 1.3: The BBC African Footballer of the Year's television/radio coverage is on the BBC network.

Retrieved items:
<item 1>
Premier League
Premier League Founded 20 February 1992; 26 years ago (1992 - 02 - 20) Country England (19 teams) Other club (s) from Wales (1 team) Confederation UEFA Number
of teams 20 Level on pyramid Relegation to EFL Championship Domestic cup (s) FA Cup FA Community Shield League cup (s) EFL Cup International cup (s) UEFA
Champions League UEFA Europa League Current champions Manchester City (3rd title) (2017 -- 18) Most championships Manchester United (13 titles) Most appearances
Gareth Barry (653) Top goalscorer Alan Shearer (260 goals) TV partners Sky Sports and BT Sport (live matches) Sky Sports and BBC (highlights) Website
premierleague.com 2018 -- 19 Premier League
</item 1>

<item 2>
BBC Sports Personality of the Year Award
The BBC Sports Personality of the Year Award is the main award of the BBC Sports Personality of the Year ceremony, which takes place each December. The winner
is the sportsperson, judged by a public vote, to have achieved the most that year. The recipient must either be British or reside and play a significant amount
of their sport in the United Kingdom. The winner is selected by a public - vote from a pre-determined shortlist. The most recent award winner is athlete Sir Mo
Farah, who won in 2017.
</item 2>

<item 3>
Premier League
Premier League Founded 20 February 1992 Country England (19 teams) Other club (s) from Wales (1 team) Confederation UEFA Number of teams 20 Level on pyramid
Relegation to EFL Championship Domestic cup (s) FA Cup FA Community Shield League cup (s) EFL Cup International cup (s) UEFA Champions League UEFA Europa League
Current champions Chelsea (5th title) (2016 -- 17) Most championships Manchester United (13 titles) TV partners Sky Sports and BT Sport (live matches) Sky
Sports and BBC (highlights) Website premierleague.com 2017 -- 18 Premier League
</item 3>

<item 4>
BBC African Footballer of the Year
BBC African Footballer of the Year Presented by BBC World Service First awarded 1992 Currently held by Mohamed Salah Television / radio coverage Network BBC
</item 4>

<item 5>
FA Cup
ITV lost the rights to the FA Cup beginning with the 2014 -- 15 FA Cup, terrestrial rights will return to BBC Sport, with the final being shown on BBC One while
BT Sport hold the pay TV rights. Under this deal, the BBC will show around the same number of games as ITV and still having the first pick for each round.
</item 5>

<item 6>
London
London's most popular sport is football and it has fourteen League football clubs, including five in the Premier League: Arsenal, Chelsea, Crystal Palace,
Tottenham Hotspur, and West Ham United. Among other professional teams based in London include Fulham, Queens Park Rangers, Millwall and Charlton Athletic. In
May 2012, Chelsea became the first London club to win the UEFA Champions League. Aside from Arsenal, Chelsea and Tottenham, none of the other London clubs have
ever won the national league title.
</item 6>

<item 7>
Everton F.C.
The club also owned and operated a professional basketball team, by the name of Everton Tigers, who compete in the elite British Basketball League. The team was
launched in the summer of 2007 as part of the clubs' Community programme, and play their home games at the Greenbank Sports Academy. The team was an amalgam of
the Toxteth Tigers community youth programme which started in 1968. The team quickly became one of the most successful in the league winning the BBL Cup in 2009
and the play-offs in 2010. However Everton withdrew funding before the 2010–11 season and the team was re launched as the Mersey Tigers.
</item 7>

<item 8>
2017–18 FA Cup
The draw for the quarter - finals took place on 17 February 2018 at 20: 00 GMT and was broadcast live on BT Sport, the BBC Sport website and app, and BBC Radio
5 Live. This round included one team from Level 3 still in the competition, Wigan Athletic, who were the lowest - ranked team in this round.
</item 8>

<item 9>
UEFA Men's Player of the Year Award
Year Player Club UEFA Best Player in Europe Award 2010 -- 11 Lionel Messi Barcelona 2011 -- 12 Andrés Iniesta Barcelona 2012 -- 13 Franck Ribéry Bayern Munich
2013 -- 14 Cristiano Ronaldo Real Madrid 2014 -- 15 Lionel Messi Barcelona 2015 -- 16 Cristiano Ronaldo Real Madrid UEFA Men's Player of the Year Award 2016 --
17 Cristiano Ronaldo Real Madrid
</item 9>

<item 10>
Liverpool F.C.
Liverpool Football Club is a professional football club in Liverpool, England, that competes in the Premier League, the top tier of English football. The club
has won 5 European Cups, more than any other English club, 3 UEFA Cups, 3 UEFA Super Cups, 18 League titles, 7 FA Cups, 8 League Cups, and 15 FA Community
Shields.
</item 10>
=== END ITEM id=215d9ccb5a4a6ff9 ===

=== ITEM id=c0101a9b18273bb9 ===
Gold sentences and facts:
Sentence 0: Some buyers lamented the small size of the first Japanese compacts, and both Toyota and Nissan (then known as Datsun) introduced larger cars such as the Toyota Corona Mark II, the Toyota Cressida, the Mazda 616 and Datsun 810, which added passenger space and amenities such as air conditioning, power steering, AM-FM radios, and even power windows and central locking without increasing the price of the vehicle. A decade after the 1973 oil crisis, Honda, Toyota and Nissan, affected by the 1981 voluntary export restraints, opened US assembly plants and established their luxury divisions (Acura, Lexus and Infiniti, respectively) to distinguish themselves from their mass-market brands.
  Fact 0.0: Some buyers lamented the small size of the first Japanese compacts.
  Fact 0.1: Toyota and Nissan (then known as Datsun) introduced larger cars.
  Fact 0.2: The larger cars introduced by Toyota and Nissan included the Toyota Corona Mark II.
  Fact 0.3: The larger cars introduced by Toyota and Nissan included the Toyota Cressida.
  Fact 0.4: The larger cars introduced by Toyota and Nissan included the Mazda 616.
  Fact 0.5: The larger cars introduced by Toyota and Nissan included the Datsun 810.
  Fact 0.6: The larger cars added passenger space and amenities such as air conditioning, power steering, AM-FM radios, and even power windows and central locking.
  Fact 0.7: The larger cars added these amenities without increasing the price of the vehicle.
  Fact 0.8: A decade after the 1973 oil crisis, Honda, Toyota and Nissan opened US assembly plants.
  Fact 0.9: Honda, Toyota and Nissan were affected by the 1981 voluntary export restraints.
  Fact 0.10: Honda, Toyota and Nissan established their luxury divisions, Acura, Lexus and Infiniti, respectively.
  Fact 0.11: The luxury divisions were established to distinguish Honda, Toyota and Nissan from their mass-market brands.
Sentence 1: Rank Group Country Vehicles Toyota Japan 10,213,486 Volkswagen Group Germany 10,126,281 Hyundai South Korea 7,889,538 General Motors United States 7,793,066 5 Ford United States 6,429,485 6 Nissan Japan 5,556,241 7 Honda Japan 4,999,266 8 Fiat Chrysler Automobiles Italy / United States 4,681,457 9 Renault France 3,373,278 10 PSA France 3,152,787 11 Suzuki Japan 2,945,295 12 SAIC China 2,566,793 13 Daimler Germany 2,526,450 14 BMW Germany 2,359,756 15 Changan China 1,715,871
  Fact 1.0: Rank Group Country Vehicles: Toyota, Japan, 10,213,486 vehicles.
  Fact 1.1: Rank Group Country Vehicles: Volkswagen Group, Germany, 10,126,281 vehicles.
  Fact 1.2: Rank Group Country Vehicles: Hyundai, South Korea, 7,889,538 vehicles.
  Fact 1.3: Rank Group Country Vehicles: General Motors, United States, 7,793,066 vehicles.
  Fact 1.4: Rank 5: Ford, United States, 6,429,485 vehicles.
  Fact 1.5: Rank 6: Nissan, Japan, 5,556,241 vehicles.
  Fact 1.6: Rank 7: Honda, Japan, 4,999,266 vehicles.
  Fact 1.7: Rank 8: Fiat Chrysler Automobiles, Italy / United States, 4,681,457 vehicles.
  Fact 1.8: Rank 9: Renault, France, 3,373,278 vehicles.
  Fact 1.9: Rank 10: PSA, France, 3,152,787 vehicles.
  Fact 1.10: Rank 11: Suzuki, Japan, 2,945,295 vehicles.
  Fact 1.11: Rank 12: SAIC, China, 2,566,793 vehicles.
  Fact 1.12: Rank 13: Daimler, Germany, 2,526,450 vehicles.
  Fact 1.13: Rank 14: BMW, Germany, 2,359,756 vehicles.
  Fact 1.14: Rank 15: Changan, China, 1,715,871 vehicles.
Sentence 2: A facelift was designed through late 2010 and patented on 7 January 2011 under design registration number 001845801 - 0004. The facelift was unveiled at the March 2012 Geneva Motor Show with new wheels, interior colors, new head and tail lamps and new grilles. New LED running lights were introduced as well. The F Sport was introduced, with a honeycomb grille, 8 - speed automatic transmission, and a unique sporty interior. In the US, the new model uses the Lexus Enform telematics system, which includes the Safety Connect SOS system and Shazam tagging. Sales began worldwide in April 2012 for the RX 350 and RX 450h, with sales for the F - Sport variants starting in July of the same year.
  Fact 2.0: A facelift was designed through late 2010.
  Fact 2.1: The facelift was patented on 7 January 2011 under design registration number 001845801-0004.
  Fact 2.2: The facelift was unveiled at the March 2012 Geneva Motor Show.
  Fact 2.3: The facelift included new wheels, interior colors, new head and tail lamps and new grilles.
  Fact 2.4: The facelift introduced new LED running lights.
  Fact 2.5: The F Sport was introduced with a honeycomb grille.
  Fact 2.6: The F Sport has an 8-speed automatic transmission.
  Fact 2.7: The F Sport has a unique sporty interior.
  Fact 2.8: In the US, the new model uses the Lexus Enform telematics system.
  Fact 2.9: The Lexus Enform telematics system includes the Safety Connect SOS system and Shazam tagging.
  Fact 2.10: Sales began worldwide in April 2012 for the RX 350 and RX 450h.
  Fact 2.11: Sales of the F Sport variants started in July 2012.

Retrieved items:
<item 1>
Scion (automobile)
Scion is a discontinued marque of Toyota that started in 2003. It was designed as an extension of its efforts to appeal towards younger customers. The Scion
brand primarily featured sports compact vehicles (primarily badge engineered from Toyota's international models), a simplified "pure price" model, and eschewed
trim levels in favor of offering a single trim for each vehicle with a range of factory and aftermarket options for buyers to choose from to personalize their
vehicle. The "Scion" name, meaning the descendant of a family or heir, refers both to the brand's cars and their owners. The brand first soft launched in the
United States at selected Toyota dealers in the state of California in June 2003, before expanding nationwide by February 2004. In 2010, Scion expanded into
Canada. In an effort to target the generation Y demographic, Scion primarily relied on guerrilla and viral marketing techniques.
</item 1>

<item 2>
1973 oil crisis
Some buyers lamented the small size of the first Japanese compacts, and both Toyota and Nissan (then known as Datsun) introduced larger cars such as the Toyota
Corona Mark II, the Toyota Cressida, the Mazda 616 and Datsun 810, which added passenger space and amenities such as air conditioning, power steering, AM-FM
radios, and even power windows and central locking without increasing the price of the vehicle. A decade after the 1973 oil crisis, Honda, Toyota and Nissan,
affected by the 1981 voluntary export restraints, opened US assembly plants and established their luxury divisions (Acura, Lexus and Infiniti, respectively) to
distinguish themselves from their mass-market brands.
</item 2>

<item 3>
Hyundai Trago
The Hyundai Trago (hangul:현대 트라고) is a line of heavy-duty commercial vehicle by Hyundai Motor Company in luxury commercial vehicle. The range was primarily
available as luxury cargo and dump truck, tractor. Its model truck name is 'Hyundai', but in USA and Canada it was known as Bering HD or Bering HDMX, and Korea
truck based it was known as Hyundai New Power Truck.
</item 3>

<item 4>
1973 oil crisis
The crisis reduced the demand for large cars. Japanese imports, primarily the Toyota Corona, the Toyota Corolla, the Datsun B210, the Datsun 510, the Honda
Civic, the Mitsubishi Galant (a captive import from Chrysler sold as the Dodge Colt), the Subaru DL, and later the Honda Accord all had four cylinder engines
that were more fuel efficient than the typical American V8 and six cylinder engines. Japanese imports became mass-market leaders with unibody construction and
front-wheel drive, which became de facto standards.
</item 4>

<item 5>
Scion bbX
The Scion bbX was first concept car to be revealed by Toyota for its daughter company, Scion. The concept was first shown at the New York International Auto
Show in 2003. As shown at the motor show, the bbX is very similar to the design of the Scion xB, sold for two generations from 2003 to 2015.
</item 5>

<item 6>
Acura RL
The first-generation Acura RL was a rebadged version of the third-generation Honda Legend, and was first introduced to the North American market in 1996, to
replace the second-generation Acura Legend. The second-generation Acura RL was a rebadged version of the fourth-generation Honda Legend, introduced to the North
American market in September 2004, as a 2005 model. This iteration of the RL received an extensive mid-generational facelift for the 2009 model year, and a
further update for 2011. The third-generation debuted for the 2014 model year as the Acura RLX.
</item 6>

<item 7>
Genesis Motor
Genesis Motors is the luxury vehicle division of the South Korean vehicle manufacturer Hyundai Motor Group. Initially envisioned along with the plan for
Hyundai's new luxury sedan Hyundai Genesis in 2004, the Genesis brand was officially announced as a standalone marque on 4 November 2015.
</item 7>

<item 8>
Lincoln Town Car
Lincoln Town Car Overview Manufacturer The Lincoln Motor Company (Ford Motor Company) Production 1980 -- 2011 Model years 1981 -- 2011 Body and chassis Class
Full - size luxury car (F) Layout FR layout Platform Ford Panther platform Related Mercury Grand Marquis Ford Crown Victoria Chronology Predecessor Lincoln
Continental (1980) Successor Lincoln MKS (full - size sedan) Lincoln Continental (2017)
</item 8>

<item 9>
Rolls-Royce Cullinan
Series production of the Cullinan is expected to begin in the second half of 2018, while first customer deliveries will take place in the first quarter of 2019.
</item 9>

<item 10>
Delage
Delage was a French luxury automobile and racecar company founded in 1905 by Louis Delage in Levallois-Perret near Paris; it was acquired by Delahaye in 1935
and ceased operation in 1953.
</item 10>

<item 11>
Nissan Armada
On February 10, 2016, Nissan unveiled the second generation Armada at the Chicago Auto Show, and went on sale in August 2016 as a 2017 model. This version is
based on the Nissan Patrol and Infiniti QX80, and is assembled in Japan, except for the Endurance V8 engine, which is assembled in Decherd, Tennessee. The
Armada grew in length and width, but the wheelbase and height were moderately reduced. In addition to the Endurance V8, a seven - speed transmission was
introduced to improve fuel economy, acceleration and torque, along with an increase in horsepower from 317 to 390 hp at 5,200 rpm. The exterior moderately
differs from the updated Patrol, that was introduced in early 2014. As with the previous generation, the Armada continued to offer 2WD and 4WD and available in
SV, SL, and Platinum trims.
</item 11>

<item 12>
Infiniti J30
The Infiniti J30, or Nissan Leopard J Ferie in Japan, was a rear wheel drive luxury car. The J30 went into production on April 7, 1992 as a 1993 model to
replace the M30 (which was a coupe), and was launched in the United States after its competitor, the Lexus GS. The car was designed to slot between the smaller
G20 and the larger Q45, as Infiniti's first mid-size sedan to compete directly with the Acura Legend. Also, it was fairly small but featured rounded styling
uncharacteristic of the crowded executive car class, that is now reminiscent of a four-door coupé. Chief designer for the J30 was Jerry Hirshberg, president of
Nissan Design International (NDI) and exterior designer Doug Wilson in 1988-1989. Design work was frozen in 1989. In a promotional video produced in 1994, it
was referred to as a "personal luxury sedan" as attempt to define it as a four-door coupé. It has the round looks of the Nissan Altima/Bluebird U13.
</item 12>

<item 13>
Acura MDX
The Acura MDX, or Honda MDX as known in Japan and Australia (only the first generation was imported), is a mid-size three-row luxury crossover, produced by the
Japanese automaker Honda under its Acura luxury nameplate since 2000. The alphanumeric moniker stands for "Multi-Dimensional luxury". According to Honda, the
MDX is the best-selling three-row luxury crossover of all time, with cumulative U.S. sales expected to surpass 700,000 units before the end of 2014. It has
ranked as the second-best selling luxury crossover after the Lexus RX, which offers only two rows of seats.
</item 13>

<item 14>
Scion xD
The Scion xD is a five-door subcompact hatchback marketed in the U.S. and Canada by Japanese manufacturer Toyota beginning with the 2008 model year — replacing
the xA. The Scion xD and the second generation xB were first shown to the public on February 8, 2007 at the Chicago Auto Show. The xD appeared in Scion
showrooms in mid-2007 in the USA and in 2011 for Canada. The Scion xD was discontinued in 2014, and was succeeded by the Toyota C-HR in 2017.
</item 14>

<item 15>
HPD ARX-03
The HPD ARX-03a, ARX-03b, and ARX-03c are Le Mans Prototypes race cars developed by Honda Performance Development in 2012. The 03a model utilizes a Honda V8
engine for use in the LMP1 category, while the 03b uses a turbocharged V6 engine for the LMP2 category. Three teams have already announced their use of the
ARX-03 in the FIA World Endurance Championship and the American Le Mans Series, as well as at the 24 Hours of Le Mans. Muscle Milk Pickett Racing have purchased
an 03a for use in the American Le Mans Series, joined by two 03bs for Level 5 Motorsports. In the FIA World Endurance Championship, Strakka Racing and JRM
Racing will campaign a single 03a each, joined by a single-car 03b entry by Starworks Motorsport in LMP2.
</item 15>

<item 16>
Scion Fuse
The Scion Fuse is a concept car created under one of Toyota's brands, Scion. The Fuse was built by Five Axis Models in Huntington Beach, CA with assistance from
MillenWorks. It was first introduced at the 2006 New York International Auto Show. According to Scion, the Fuse is a 2-door coupe with 4 seats and swan doors
for clearer ground clearance.
</item 16>

<item 17>
Jaguar E-Pace
The Jaguar E-Pace is a subcompact luxury crossover SUV produced by the British car manufacturer Jaguar Land Rover (JLR). It was officially revealed on 13 July
2017.
</item 17>

<item 18>
Mercedes-Benz G-Class
The Mercedes - Benz G - Class, sometimes called G - Wagen (short for Geländewagen, ``cross country vehicle ''), is a mid-size four - wheel drive luxury SUV
manufactured by Magna Steyr (formerly Steyr - Daimler - Puch) in Austria and sold by Mercedes - Benz. In certain markets, it has been sold under the Puch name
as Puch G. The G - wagen is characterised by its boxy styling and body - on - frame construction. It uses three fully locking differentials, one of the few
vehicles to have such a feature. Despite the introduction of an intended replacement, the unibody SUV Mercedes - Benz GL - Class in 2006, the G - Class is still
in production and is one of the longest produced Mercedes - Benz in Daimler's history, with a span of 35 years. Only the Unimog surpasses it.
</item 18>

<item 19>
Toyota
From September 1947, Toyota's small - sized vehicles were sold under the name ``Toyopet ''(トヨペット). The first vehicle sold under this name was the Toyopet SA,
but it also included vehicles such as the Toyopet SB light truck, Toyopet Stout light truck, Toyopet Crown, Toyopet Master, and the Toyopet Corona. The word``
Toyopet (Japanese article)'' was a nickname given to the Toyota SA due to its small size, as the result of a naming contest the Toyota Company organized in
1947. However, when Toyota eventually entered the American market in 1957 with the Crown, the name was not well received due to connotations of toys and pets.
The name was soon dropped for the American market, but continued in other markets until the mid-1960s.
</item 19>

<item 20>
Duesenberg Model J
The Duesenberg Model J is a luxury automobile made by Duesenberg. Intended to compete with the most luxurious and powerful cars in the world, it was introduced
in 1928, the year before the stock market crash that led to the Great Depression. The Model J, available with a supercharger after 1932, was sold until 1937.
</item 20>

<item 21>
Acura EL
The Acura EL is a subcompact executive car that was built at Honda's Alliston, Ontario, plant, and also the first Acura built in Canada. The EL is a
badge-engineered Honda Civic with a higher level of features.
</item 21>

<item 22>
Acura Legend
The Acura Legend is a mid-size luxury/executive car manufactured by Honda. It was sold in the U.S., Canada, and parts of China under Honda's luxury brand,
Acura, from 1985 to 1995, as both a sedan, which was classified as a full-size car, and a coupe, which was classified as a mid-size car (similar to how the
Honda Accord is set up today). It was the first flagship sedan sold under the Acura nameplate, until being renamed in 1996 as the Acura 3.5RL. The 3.5RL was the
North American version of the KA9 series Honda Legend.
</item 22>

<item 23>
Hyundai Universe
The Hyundai Universe (hangul:현대 유니버스) is a heavy-duty luxury coach built by Hyundai Motor Company. It is primarily available as luxury hi-classic tourist buses.
</item 23>

<item 24>
Bristol 406
The Bristol 406 was a luxury car produced between 1958 and 1961 by British manufacturer Bristol Aeroplane Co. Their cars were constructed to very high
engineering standards and were intended to be long-lasting to justify their very high price. Buyers might arrange considerable changes to the specification of
their own particular vehicle. Bristol Aeroplane's car division later became Bristol Cars.
</item 24>

<item 25>
Toyota Racing Development
Toyota Racing Development (also known by its abbreviation TRD) is the in - house tuning shop for all Toyota, Lexus and formerly Scion cars. TRD is responsible
both for improving street cars for more performance and supporting Toyota's racing interests around the world. TRD produces various tuning products and
accessories, including performance suspension components, superchargers, and wheels. TRD parts are available through Toyota dealers, and are also available as
accessories on brand - new Toyotas and Scions. Performance parts for Lexus vehicles are now labeled as F - Sport and performance Lexus models are labeled F to
distinguish Lexus's F division from TRD.
</item 25>

<item 26>
Pontiac Bonneville Special
The Pontiac Bonneville Special is a purpose-built concept car unveiled at the General Motors Motorama in 1954, the first 2-seater sports car Pontiac had ever
produced. Conceived by renowned designer Harley J. Earl and hand built by Homer C. LaGassey Jr. and Paul Gilland, the "Special" is a grand touring sport coupé
that incorporated innovative styling like a Plexiglas canopy with gull-wing windows on a sleek fiberglass body. The name "Bonneville" was meant to convey high
performance, inspired by a trip Earl had taken to Bonneville Salt Flats in Utah to observe speed trials there. It was the first GM vehicle to carry the name,
subsequently given to the Division's full-size performance car, the Bonneville, which carried it for 47 years.
</item 26>

<item 27>
Nissan Fuga
The Nissan Fuga (Japanese: 日産・フーガ "Nissan Fūga") is a mid-size luxury sedan produced by Japanese automaker Nissan since October 2004. It is built on a wider,
stretched wheelbase version of the Nissan FM platform. After the Nissan Cima and Nissan President were discontinued in August 2010, the Fuga became Nissan's
flagship vehicle. In North America and Europe, the Fuga is sold as the second and third-generation Infiniti M (Q70 from 2014), where it has been the flagship of
the Infiniti luxury division of Nissan since 2006.
</item 27>

<item 28>
Acura RL
The Acura RL is a mid-sized / executive luxury car that was manufactured by the Acura division of Honda for the 1996–2012 model years over two generations. The
RL was the flagship of the marque, having succeeded the Acura Legend, and was replaced in 2013 by the Acura RLX. All models of the Legend, RL and RLX lines have
been adapted from the Japanese domestic market Honda Legend. The model name "RL" is an abbreviation for "Refined Luxury."
</item 28>

<item 29>
Russell Motor Car Company
The Russell Motor Car Company was an automobile manufacturer in Toronto, Canada, that produced cars from 1904 to 1916. The company is considered to have
produced Canada's first successful automobile.
</item 29>

<item 30>
Nissan Rogue
Nissan Rogue 2014 S AWD Overview Production 2013 -- present Assembly Smyrna, Tennessee, United States (Nissan USA) Designer Keisuke Otsuki Body and chassis
Platform Nissan CMF platform (CMF - CD) Related Nissan Rogue Nissan Qashqai Renault Koleos Powertrain Engine Petrol 2.0 L MR20DD 143 hp (106 kW) I4 (144 hp for
X-Trail Hybrid) 2.5 L QR25DE 170 hp (126 kW) I4 Diesel 2.0 L 177 bhp (130kW) I4) 1.6 L Y9M 130 bhp (96 kW) I4 Transmission 6 - speed manual 6 - speed automatic
CVT Dimensions Wheelbase 2,705 mm (106.5 in) Length 4,641 mm (182.7 in) Width 1,820 mm (71.65 in) Height 1,709 mm (67.3 in) Chronology Predecessor Nissan
Qashqai + 2 (7 passenger models only)
</item 30>

<item 31>
Nissan Rogue
The Nissan Rogue is a compact crossover SUV produced by the Japanese automaker Nissan. It made its debut in October 2007 for the 2008 model year. The current
model, the second generation launched in 2013, is the North American version of the Nissan X-Trail. It is currently Nissan's best - selling vehicle in the
United States.
</item 31>

<item 32>
Mercedes-Benz G-Class
The Mercedes - Benz G - Class, sometimes called G - Wagen (short for Geländewagen, ``cross country vehicle ''), is a mid-size four - wheel drive luxury SUV
manufactured by Magna Steyr (formerly Steyr - Daimler - Puch) in Austria and sold by Mercedes - Benz. In certain markets, it has been sold under the Puch name
as Puch G. The G - wagen is characterized by its boxy styling and body - on - frame construction. It uses three fully locking differentials, one of the few
vehicles to have such a feature. Despite the introduction of an intended replacement, the unibody SUV Mercedes - Benz GL - Class in 2006, the G - Class is still
in production and is one of the longest produced Mercedes - Benz in Daimler's history, with a span of 35 years. Only the Unimog surpasses it.
</item 32>

<item 33>
Toyopet Master
The Toyopet Master, introduced in January 1955, is a passenger car that was an update to the SF/RH model with a modernized body. As for its predecessor, it has
a ladder frame with leaf sprung front and rear axles. The Toyopet Master was an evolution of an earlier Toyota sedan called the Toyota SF/RH model (also known
as the Super), and was sold in parallel with the first Toyota Crown. The more conservative Master was introduced as a frugally equipped version meant for taxi
usage. The Master and Crown shared the same R-series engine, which produces in the Master. It was sold at a chain of Toyota Japan dealerships called "Toyota
Store", next to the more upscale Crown, which was intended as a private purchase alternative to the Master.
</item 33>

<item 34>
Infiniti Q45
The Infiniti Q45 is a full-size luxury car which was sold by Nissan's Infiniti brand from 1989 until 2006. It is a rear wheel drive, four-door sedan powered by
a V8 engine. Early generations were based on the automaker's Japanese-market flagship sedan, the Nissan President, while models produced after 1996 were based
on the slightly smaller Nissan Cima. Exports of the Q45 ceased after 2006, but the Cima continued to be sold in Japan until August 2010, when production of both
the Cima and President ended.
</item 34>

<item 35>
Lexus RX
A facelift was designed through late 2010 and patented on 7 January 2011 under design registration number 001845801 - 0004. The facelift was unveiled at the
March 2012 Geneva Motor Show with new wheels, interior colors, new head and tail lamps and new grilles. New LED running lights were introduced as well. The F
Sport was introduced, with a honeycomb grille, 8 - speed automatic transmission, and a unique sporty interior. In the US, the new model uses the Lexus Enform
telematics system, which includes the Safety Connect SOS system and Shazam tagging. Sales began worldwide in April 2012 for the RX 350 and RX 450h, with sales
for the F - Sport variants starting in July of the same year.
</item 35>

<item 36>
Acura ZDX
The Acura ZDX is a mid-size luxury crossover SUV developed by Honda for its upmarket brand Acura. The car was originally scheduled to be called the Acura MSX.
The ZDX debuted at the 2009 New York International Auto Show on April 8, 2009. The vehicle was also the first to be completely designed at Acura's southern
California design studio in Torrance.
</item 36>

<item 37>
Acura RLX
The Acura RLX is a full-size luxury sedan manufactured by Honda and sold under their Acura division, released in 2013. Succeeding the Acura RL, the RLX offers
two versions, a front-wheel drive base model equipped with Acura's Precision All-Wheel Steer (P-AWS) four-wheel steering system, and a hybrid variant featuring
SH-AWD that serves as Acura's flagship. The JDM version, the Honda Legend, is only offered with the SH-AWD powertrain.
</item 37>

<item 38>
Acura RDX
Second generation Acura RDX 2013 Acura RDX Overview Production Mar 2012 -- present Model years 2013 -- present Assembly East Liberty, Ohio, United States East
Liberty Auto Plant Powertrain Engine 3.0 L J30Y1 V6 (China Only) 3.5 L J35Y V6 Transmission 6 - speed automatic Dimensions Wheelbase 105.7 inches (9 foot 6
inches Length 183.7 inches (16 ft 7 inches Width 73 inches (6 foot 7 inches) Height 64.2 inches (5 foot 8 inches Curb weight 3,717 lb (1,686 kg) (FWD) 3,838 lb
(1,741 kg) (AWD)
</item 38>

<item 39>
Pontiac Firebird
Pontiac Firebird Trans Am Overview Manufacturer General Motors Production 1969 -- 2002 Body and chassis Class Pony car, Muscle car Body style 2 - door
convertible 1969, 1987 -- 1989 Pontiac sanctioned special edition, 1991 -- 1992, 1994 -- 2002 2 - door coupe 1969 -- 2002 Layout FR layout Platform F - body
</item 39>

<item 40>
Automotive industry
Rank Group Country Vehicles Toyota Japan 10,213,486 Volkswagen Group Germany 10,126,281 Hyundai South Korea 7,889,538 General Motors United States 7,793,066 5
Ford United States 6,429,485 6 Nissan Japan 5,556,241 7 Honda Japan 4,999,266 8 Fiat Chrysler Automobiles Italy / United States 4,681,457 9 Renault France
3,373,278 10 PSA France 3,152,787 11 Suzuki Japan 2,945,295 12 SAIC China 2,566,793 13 Daimler Germany 2,526,450 14 BMW Germany 2,359,756 15 Changan China
1,715,871
</item 40>

<item 41>
BMW 1 Series
The first generation was produced in hatchback, coupe and convertible body styles. Since the second generation (introduced in 2013), the coupé and convertible
models have been marketed as the 2 Series, therefore the 1 Series range no longer includes these body styles. A sedan model became available for the Chinese
market in 2017.
</item 41>

<item 42>
Bristol 403
The Bristol 403 is a luxury car which was produced from 1953 to 1955 by British manufacturer Bristol Aeroplane Co. (whose car division later became Bristol
Cars). The 403 was the third of the eventual five series of Bristols powered by the BMW-derived pushrod straight-six engine. It replaced the Bristol 401 and 402
in 1953 and continued in production for two years.
</item 42>

<item 43>
Toyopet Master
The Toyopet Master range also included the Masterline RR16 pickup, the Masterline RR17 van and the Masterline RR19 double pickup (with two rows of seats). They
were introduced in November 1955, originally only as a single-cab pickup and a van. The double pickup was added in August 1956, around which time the engine was
upgraded to provide . These replaced the SG commercial models and were the first car-based trucks to enter production in Japan. The Masterline commercial models
were carried over after the discontinuation of the Master. They were built until replaced by a new Crown-based Masterline in March 1959, for the Toyota Store
sales channel. A smaller Coronaline version was also developed to be sold through Toyopet dealers.
</item 43>

<item 44>
Toyota
By the early 1960s, the US had begun placing stiff import tariffs on certain vehicles. The so - called ``chicken tax ''of 1964 placed a 25% tax on imported
light trucks. In response to the tariff, Toyota, Nissan Motor Co. and Honda Motor Co. began building plants in the US by the early 1980s.
</item 44>

<item 45>
Infiniti Kuraza
The Infiniti Kuraza is a concept car designed by Nissan, under the Infiniti brand at the Nissan Technical Center in Atsugi, Japan, headed by product design
director Kojii Nagano. It made its world debut in Detroit, at the 2005 North American International Auto Show. The Infiniti Kuraza ultimately never made it to
production.
</item 45>

<item 46>
Datsun 1500, 1600, 2000 Roadster
The Datsun 1500/1600/2000 Roadster, also known as the Datsun Fairlady in certain markets, is a sports car produced by Datsun in Japan from 1961 to 1970. It made
its debut at the Tokyo Motor show in 1961, several months before the roll-out of the MGB.
</item 46>

<item 47>
Ferrari 575M Maranello
The Ferrari 575M Maranello (Type F133) is a two-seat, two-door, grand tourer manufactured by Italian automobile manufacturer Ferrari. Launched in 2002, it is
essentially an updated 550 Maranello featuring minor styling changes from Pininfarina. The 575M was replaced by the 599 GTB in the first half of 2006.
</item 47>

<item 48>
Nissan Actic
The Nissan Actic was a concept car design study by Nissan Design America in La Jolla, California, and presented at the 2004 North American International Auto
Show. The vehicle itself is a crossover SUV style, with smooth, bullet-shaped bodywork that looks vaguely like a small Nissan Murano.
</item 48>

<item 49>
PD-4501 Scenicruiser
The GMC PD-4501 Scenicruiser, manufactured by General Motors for The Greyhound Corporation, was a three-axle monocoque two-level coach used by Greyhound from
July 1954 into the mid-70's. 1,001 were made between 1954 and 1956.
</item 49>

<item 50>
General Motors EN-V
Designed for urban environments and around an extrapolation of the P.U.M.A. prototype announced by GM and Segway in 2009, the EN-V was unveiled at the joint GM
& SAIC pavilion at the Expo 2010 in Shanghai from 1 May through 31 October 2010. Three different vehicles are showcased, 笑 "Xiao" (Laugh), 骄 "Jiao" (Pride) and
妙 "Miao" (Magic).
</item 50>
=== END ITEM id=c0101a9b18273bb9 ===
