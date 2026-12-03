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

This file has 7 items.

=== ITEM id=a01934ff1c2a7803 ===
Gold sentences and facts:
Sentence 0: Carver was born in Clatskanie, Oregon, a mill town on the Columbia River, and grew up in Yakima, Washington, the son of Ella Beatrice (née Casey) and Clevie Raymond Carver. His father, a sawmill worker from Arkansas, was a fisherman and heavy drinker. Carver's mother worked on and off as a waitress and a retail clerk. His brother, James Franklin Carver, was born in 1943.
  Fact 0.0: Carver was born in Clatskanie, Oregon.
  Fact 0.1: Clatskanie, Oregon is a mill town on the Columbia River.
  Fact 0.2: Carver grew up in Yakima, Washington.
  Fact 0.3: Carver is the son of Ella Beatrice (née Casey) and Clevie Raymond Carver.
  Fact 0.4: Carver's father was a sawmill worker from Arkansas.
  Fact 0.5: Carver's father was a fisherman.
  Fact 0.6: Carver's father was a heavy drinker.
  Fact 0.7: Carver's mother worked on and off as a waitress.
  Fact 0.8: Carver's mother worked on and off as a retail clerk.
  Fact 0.9: Carver's brother, James Franklin Carver, was born in 1943.
Sentence 1: Elephant is a collection of short stories by American writer Raymond Carver published in Great Britain, 1988. The stories in the collection were first published in the United States in "Where I'm Calling From: New & Selected Stories" (1988).
  Fact 1.0: Elephant is a collection of short stories by American writer Raymond Carver.
  Fact 1.1: Elephant was published in Great Britain in 1988.
  Fact 1.2: The stories in Elephant were first published in the United States in 'Where I'm Calling From: New & Selected Stories' (1988).

Retrieved items:
<item 1>
Raymond Carver bibliography
The bibliography of Raymond Carver consists of 72 short stories, 306 poems, a novel fragment, a one-act play, a screenplay co-written with Tess Gallagher, and
32 pieces of non-fiction (essays, a meditation, introductions, and book reviews). In 2009 the 17 stories collected in "What We Talk About When We Talk About
Love" were published in their manuscript form, prior to Gordon Lish's extensive editing, under the title "Beginners".
</item 1>

<item 2>
Raymond Carver
Carver was born in Clatskanie, Oregon, a mill town on the Columbia River, and grew up in Yakima, Washington, the son of Ella Beatrice (née Casey) and Clevie
Raymond Carver. His father, a sawmill worker from Arkansas, was a fisherman and heavy drinker. Carver's mother worked on and off as a waitress and a retail
clerk. His brother, James Franklin Carver, was born in 1943.
</item 2>

<item 3>
Elephant (stories)
Elephant is a collection of short stories by American writer Raymond Carver published in Great Britain, 1988. The stories in the collection were first published
in the United States in "Where I'm Calling From: New & Selected Stories" (1988).
</item 3>

<item 4>
Ray Hackett
Ray Hackett "(né" Raymond William Hackett; 5 November 1909 Carlin, Nevada – 29 March 1987 Santa Rosa, California) was an American radio broadcast and dance
orchestra leader who flourished from 1928, while attending the University of Nevada, Reno, to the mid 1970s in the San Francisco Bay Area, where he spent most
of his professional career.
</item 4>

<item 5>
Elephant Butte, New Mexico
Elephant Butte is a city in Sierra County, New Mexico, United States, near Elephant Butte Reservoir and State Park. The population was 1,390 at the 2000 census.
</item 5>

<item 6>
David Means
David Means (born October 17, 1961) is an American short story writer and novelist based in Nyack, New York. His stories have appeared in many publications,
including "Esquire", "The New Yorker", and "Harper's". They are frequently set in the Midwest or the Rust Belt, or along the Hudson River in New York.
</item 6>

<item 7>
North African elephant
The North African elephant ("Loxodonta africana pharaohensis") was a subspecies of the African bush elephant ("Loxodonta africana"), or possibly a separate
elephant species, that existed in North Africa, north of the Sahara, until becoming extinct in Roman times. These were the famous war elephants used by Carthage
in the Punic Wars, their conflict with the Roman Republic. Although the subspecies has been formally described, it has not been widely recognized by
taxonomists. Other names for this animal include the "North African forest elephant", "Carthaginian elephant", and "Atlas elephant". Originally, its natural
range probably extended across North Africa and down to the present Sudanese and Eritrean coasts.
</item 7>

<item 8>
North African elephant
The North African elephant (Loxodonta africana pharaoensis) was a subspecies of the African bush elephant (Loxodonta africana), or possibly a separate elephant
species, that existed in North Africa north of the Sahara until becoming extinct in Roman times. These were the famous war elephants used by Carthage in the
Punic Wars, their conflict with the Roman Republic. Although the subspecies has been formally described, it has not been widely recognized by taxonomists. Other
names for this animal include the North African forest elephant, Carthaginian elephant, and Atlas elephant. Originally, its natural range probably extended
across North Africa and down to the present Sudanese and Eritrean coasts.
</item 8>

<item 9>
Elizabeth Berg (author)
Berg was born in Saint Paul, Minnesota, USA, and lived in Boston prior to her residence in Chicago. She studied English at the University of Minnesota, but
later ended up with a nursing degree. Her writing career started when she won an essay contest in "Parents" magazine. Since her debut novel in 1993, her novels
have sold in large numbers and have received several awards and nominations, even though some critics have tagged them as sentimental. She won the New England
Book Awards in 1997.
</item 9>

<item 10>
Animal's People
"Try to imagine for a moment what it must be like to be the people of Bhopal who have lived for twenty plus years watching family and friends die, descend into
madness or give birth to stillborn babies. "Animal's People", the latest offering from Indian author Indra Sinha available from Simon & Schuster Canada, does
just that."
</item 10>
=== END ITEM id=a01934ff1c2a7803 ===

=== ITEM id=32c3538bd0c7d40a ===
Gold sentences and facts:
Sentence 0: During his travels beginning in 1403, Deshin Shekpa was induced by further exhortations by the Ming court to visit Nanjing by April 10, 1407. Norbu writes that the Yongle Emperor, following the tradition of Mongol emperors and their reverence for the Sakya lamas, showed an enormous amount of deference towards Deshin Shekpa. The Yongle Emperor came out of the palace in Nanjing to greet the Karmapa and did not require him to kowtow like a tributary vassal. According to Karma Thinley, the emperor gave the Karmapa the place of honor at his left, and on a higher throne than his own. Rossabi and others describe a similar arrangement made by Kublai Khan and the Sakya Phagpa lama, writing that Kublai would "sit on a lower platform than the Tibetan cleric" when receiving religious instructions from him.
  Fact 0.0: Deshin Shekpa travelled beginning in 1403.
  Fact 0.1: Deshin Shekpa was induced by further exhortations by the Ming court to visit Nanjing.
  Fact 0.2: The visit to Nanjing was to take place by April 10, 1407.
  Fact 0.3: Norbu writes that the Yongle Emperor followed the tradition of Mongol emperors and their reverence for the Sakya lamas.
  Fact 0.4: Norbu writes that the Yongle Emperor showed an enormous amount of deference towards Deshin Shekpa.
  Fact 0.5: The Yongle Emperor came out of the palace in Nanjing to greet the Karmapa.
  Fact 0.6: The Yongle Emperor did not require the Karmapa to kowtow like a tributary vassal.
  Fact 0.7: According to Karma Thinley, the emperor gave the Karmapa the place of honor at his left.
  Fact 0.8: According to Karma Thinley, the emperor gave the Karmapa a throne higher than the emperor's own.
  Fact 0.9: Rossabi and others describe a similar arrangement made by Kublai Khan and the Sakya Phagpa lama.
  Fact 0.10: Rossabi and others write that Kublai would 'sit on a lower platform than the Tibetan cleric' when receiving religious instructions from Phagpa.
Sentence 1: The Information Office of the State Council of the PRC preserves an edict of the Zhengtong Emperor (r. 1435–1449) addressed to the Karmapa in 1445, written after the latter's agent had brought holy relics to the Ming court. Zhengtong had the following message delivered to the Great Treasure Prince of Dharma, the Karmapa:
  Fact 1.0: The Information Office of the State Council of the PRC preserves an edict of the Zhengtong Emperor.
  Fact 1.1: The Zhengtong Emperor reigned from 1435 to 1449.
  Fact 1.2: The edict was addressed to the Karmapa in 1445.
  Fact 1.3: The edict was written after the Karmapa's agent had brought holy relics to the Ming court.
  Fact 1.4: The Zhengtong Emperor had a message delivered to the Great Treasure Prince of Dharma, the Karmapa.
Sentence 2: According to the Sixth China Census, the total population of the City of Nanjing reached 8.005 million in 2010. The statistics in 2011 estimated the total population to be 8.11 million. The birth rate was 8.86 percent and the death rate was 6.88 percent. The urban area had a population of 6.47 million people. The sex ratio of the city population was 107.31 males to 100 females.
  Fact 2.0: According to the Sixth China Census, the total population of the City of Nanjing reached 8.005 million in 2010.
  Fact 2.1: The statistics in 2011 estimated the total population of the City of Nanjing to be 8.11 million.
  Fact 2.2: The birth rate in Nanjing was 8.86 percent.
  Fact 2.3: The death rate in Nanjing was 6.88 percent.
  Fact 2.4: The urban area of Nanjing had a population of 6.47 million people.
  Fact 2.5: The sex ratio of the city population of Nanjing was 107.31 males to 100 females.

Retrieved items:
<item 1>
Nanjing
Archaeological discovery shows that "Nanjing Man" lived in more than 500 thousand years ago. Zun, a kind of wine vessel, was found to exist in Beiyinyangying
culture of Nanjing in about 5000 years ago. In the late period of Shang dynasty, Taibo of Zhou came to Jiangnan and established Wu state, and the first stop is
in Nanjing area according to some historians based on discoveries in Taowu and Hushu culture. According to legend,[which?] Fuchai, King of the State of Wu,
founded a fort named Yecheng (冶城) in today's Nanjing area in 495 BC. Later in 473 BC, the State of Yue conquered Wu and constructed the fort of Yuecheng (越城) on
the outskirts of the present-day Zhonghua Gate. In 333 BC, after eliminating the State of Yue, the State of Chu built Jinling Yi (金陵邑) in the western part of
present-day Nanjing. It was renamed Moling (秣陵) during reign of Qin Shi Huang. Since then, the city experienced destruction and renewal many times.
</item 1>

<item 2>
Sino-Tibetan relations during the Ming dynasty
According to Chen, the Ming officer of Hezhou (modern day Linxia) informed the Hongwu Emperor that the general situation in Dbus and Gtsang "was under control,"
and so he suggested to the emperor that he offer the second Phagmodru ruler, Jamyang Shakya Gyaltsen, an official title. According to the Records of the
Founding Emperor, the Hongwu Emperor issued an edict granting the title "Initiation State Master" to Sagya Gyaincain, while the latter sent envoys to the Ming
court to hand over his jade seal of authority along with tribute of colored silk and satin, statues of the Buddha, Buddhist scriptures, and sarira.
</item 2>

<item 3>
Nanjing
Zhu Yousong, however, fared a lot worse than his ancestor Zhu Yuanzhang three centuries earlier. Beset by factional conflicts, his regime could not offer
effective resistance to Qing forces, when the Qing army, led by the Manchu prince Dodo approached Jiangnan the next spring. Days after Yangzhou fell to the
Manchus in late May 1645, the Hongguang Emperor fled Nanjing, and the imperial Ming Palace was looted by local residents. On June 6, Dodo's troops approached
Nanjing, and the commander of the city's garrison, Zhao the Earl of Xincheng, promptly surrendered the city to them. The Manchus soon ordered all male residents
of the city to shave their heads in the Manchu queue way. They requisitioned a large section of the city for the bannermen's cantonment, and destroyed the
former imperial Ming Palace, but otherwise the city was spared the mass murders and destruction that befell Yangzhou.
</item 3>

<item 4>
Sino-Tibetan relations during the Ming dynasty
In his usurpation of the throne from the Jianwen Emperor (r. 1398–1402), the Yongle Emperor was aided by the Buddhist monk Yao Guangxiao, and like his father,
the Hongwu Emperor, the Yongle Emperor was "well-disposed towards Buddhism", claims Rossabi. On March 10, 1403, the Yongle Emperor invited Deshin Shekpa, 5th
Karmapa Lama (1384–1415), to his court, even though the fourth Karmapa had rejected the invitation of the Hongwu Emperor. A Tibetan translation in the 16th
century preserves the letter of the Yongle Emperor, which the Association for Asian Studies notes is polite and complimentary towards the Karmapa. The letter of
invitation reads,
</item 4>

<item 5>
Sino-Tibetan relations during the Ming dynasty
In order to seek out the Karmapa, the Yongle Emperor dispatched his eunuch Hou Xian and the Buddhist monk Zhi Guang (d. 1435) to Tibet. Traveling to Lhasa
either through Qinghai or via the Silk Road to Khotan, Hou Xian and Zhi Guang did not return to Nanjing until 1407.
</item 5>

<item 6>
Sino-Tibetan relations during the Ming dynasty
Throughout the following month, the Yongle Emperor and his court showered the Karmapa with presents. At Linggu Temple in Nanjing, he presided over the religious
ceremonies for the Yongle Emperor's deceased parents, while twenty-two days of his stay were marked by religious miracles that were recorded in five languages
on a gigantic scroll that bore the Emperor's seal. During his stay in Nanjing, Deshin Shekpa was bestowed the title "Great Treasure Prince of Dharma" by the
Yongle Emperor. Elliot Sperling asserts that the Yongle Emperor, in bestowing Deshin Shekpa with the title of "King" and praising his mystical abilities and
miracles, was trying to build an alliance with the Karmapa as the Mongols had with the Sakya lamas, but Deshin Shekpa rejected the Yongle Emperor's offer. In
fact, this was the same title that Kublai Khan had offered the Sakya Phagpa lama, but Deshin Shekpa persuaded the Yongle Emperor to grant the title to religious
leaders of other Tibetan Buddhist sects.
</item 6>

<item 7>
Nanjing
Over two centuries after the removal of the capital to Beijing, Nanjing was destined to become the capital of a Ming emperor one more time. After the fall of
Beijing to Li Zicheng's rebel forces and then to the Manchu-led Qing dynasty in the spring of 1644, the Ming prince Zhu Yousong was enthroned in Nanjing in June
1644 as the Hongguang Emperor. His short reign was described by later historians as the first reign of the so-called Southern Ming dynasty.
</item 7>

<item 8>
Nanjing
Nanjing ( listen; Chinese: 南京, "Southern Capital") is the city situated in the heartland of lower Yangtze River region in China, which has long been a major
centre of culture, education, research, politics, economy, transport networks and tourism. It is the capital city of Jiangsu province of People's Republic of
China and the second largest city in East China, with a total population of 8,216,100, and legally the capital of Republic of China which lost the mainland
during the civil war. The city whose name means "Southern Capital" has a prominent place in Chinese history and culture, having served as the capitals of
various Chinese dynasties, kingdoms and republican governments dating from the 3rd century AD to 1949. Prior to the advent of pinyin romanization, Nanjing's
city name was spelled as Nanking or Nankin.
</item 8>

<item 9>
Nanjing
As in most of eastern China the ethnic makeup of Nanjing is predominantly Han nationality (98.56 percent), with 50 other minority nationalities. In 1999, 77,394
residents belonged to minority nationalities, among which the vast majority (64,832) were Hui nationalities, contributing 83.76 percent to the minority
population. The second and third largest minority groups were Manchu (2,311) and Zhuang (533) nationalities. Most of the minority nationalities resided in
Jianye District, comprising 9.13 percent of the district's population.
</item 9>

<item 10>
Nanjing
The first emperor of the Ming dynasty, Zhu Yuanzhang (the Hongwu Emperor), who overthrew the Yuan dynasty, renamed the city Yingtian, rebuilt it, and made it
the dynastic capital in 1368. He constructed a 48 km (30 mi) long city wall around Yingtian, as well as a new Ming Palace complex, and government halls. It took
200,000 laborers 21 years to finish the project. The present-day City Wall of Nanjing was mainly built during that time and today it remains in good condition
and has been well preserved. It is among the longest surviving city walls in China. The Jianwen Emperor ruled from 1398 to 1402.
</item 10>

<item 11>
History of the Ming dynasty
After lying dormant and dilapidated for decades, the Grand Canal was restored under the Yongle Emperor's rule from 1411 -- 1415. The impetus for restoring the
canal was to solve the perennial problem of shipping grain north to Beijing. Shipping the annual 4,000,000 shi (one shi is equal to 107 liters) was made
difficult with an inefficient system of shipping grain through the East China Sea or by several different inland canals that necessitated the transferring of
grain onto several different barge types in the process, including shallow and deep - water barges. William Atwell quotes Ming dynasty sources that state the
amount of collected tax grain was actually 30 million shi (93 million bushels), much larger than what Brook notes. The Yongle Emperor commissioned some 165,000
workers to dredge the canal bed in western Shandong and built a series of fifteen canal locks. The reopening of the Grand Canal had implications for Nanjing as
well, as it was surpassed by the well - positioned city of Suzhou as the paramount commercial center of China.
</item 11>

<item 12>
Nanjing
A monument to the huge human cost of some of the gigantic construction projects of the early Ming dynasty is the Yangshan Quarry (located some 15–20 km (9–12
mi) east of the walled city and Ming Xiaoling mausoleum), where a gigantic stele, cut on the orders of the Yongle Emperor, lies abandoned, just as it was left
600 years ago when it was understood it was impossible to move or complete it.
</item 12>

<item 13>
Nanjing
As the center of the empire, early-Ming Nanjing had worldwide connections. It was home of the admiral Zheng He, who went to sail the Pacific and Indian Oceans,
and it was visited by foreign dignitaries, such as a king from Borneo (Boni 渤泥), who died during his visit to China in 1408. The Tomb of the King of Boni, with
a spirit way and a tortoise stele, was discovered in Yuhuatai District (south of the walled city) in 1958, and has been restored.
</item 13>

<item 14>
Sino-Tibetan relations during the Ming dynasty
During his travels beginning in 1403, Deshin Shekpa was induced by further exhortations by the Ming court to visit Nanjing by April 10, 1407. Norbu writes that
the Yongle Emperor, following the tradition of Mongol emperors and their reverence for the Sakya lamas, showed an enormous amount of deference towards Deshin
Shekpa. The Yongle Emperor came out of the palace in Nanjing to greet the Karmapa and did not require him to kowtow like a tributary vassal. According to Karma
Thinley, the emperor gave the Karmapa the place of honor at his left, and on a higher throne than his own. Rossabi and others describe a similar arrangement
made by Kublai Khan and the Sakya Phagpa lama, writing that Kublai would "sit on a lower platform than the Tibetan cleric" when receiving religious instructions
from him.
</item 14>

<item 15>
Nanjing
Both the Qing viceroy and the Taiping king resided in buildings that would later be known as the Presidential Palace. When Qing forces led by Zeng Guofan retook
the city in 1864, a massive slaughter occurred in the city with over 100,000 estimated to have committed suicide or fought to the death. Since the Taiping
Rebellion began, Qing forces allowed no rebels speaking its dialect to surrender. This policy of mass murder of civilians occurred in Nanjing.
</item 15>

<item 16>
Emperor Yuan of Liang
Emperor Yuan of Liang () (16 September 508 – 27 January 555), personal name Xiao Yi (蕭繹), courtesy name Shicheng (世誠), nickname Qifu (七符), was an emperor of the
Chinese Liang Dynasty. After his father Emperor Wu and brother Emperor Jianwen were successively taken hostage and controlled by the rebel general Hou Jing,
Xiao Yi was largely viewed as the "de facto" leader of Liang, and after defeating Hou in 552 declared himself emperor. In 554, after offending Yuwen Tai, the
paramount general of rival Western Wei, Western Wei forces descended on and captured his capital Jiangling (江陵, in modern Jingzhou, Hubei), executing him and
instead declaring his nephew Xiao Cha (Emperor Xuan) the Emperor of Liang.
</item 16>

<item 17>
Sino-Tibetan relations during the Ming dynasty
As evident in his imperial edicts, the Hongwu Emperor was well aware of the Buddhist link between Tibet and China and wanted to foster it. Rolpe Dorje, 4th
Karmapa Lama (1340–1383) rejected the Hongwu Emperor's invitation, although he did send some disciples as envoys to the court in Nanjing. The Hongwu Emperor
also entrusted his guru Zongluo, one of many Buddhist monks at court, to head a religious mission into Tibet in 1378–1382 in order to obtain Buddhist texts.
</item 17>

<item 18>
Nanjing
According to the Sixth China Census, the total population of the City of Nanjing reached 8.005 million in 2010. The statistics in 2011 estimated the total
population to be 8.11 million. The birth rate was 8.86 percent and the death rate was 6.88 percent. The urban area had a population of 6.47 million people. The
sex ratio of the city population was 107.31 males to 100 females.
</item 18>

<item 19>
Sino-Tibetan relations during the Ming dynasty
The Information Office of the State Council of the PRC preserves an edict of the Zhengtong Emperor (r. 1435–1449) addressed to the Karmapa in 1445, written
after the latter's agent had brought holy relics to the Ming court. Zhengtong had the following message delivered to the Great Treasure Prince of Dharma, the
Karmapa:
</item 19>

<item 20>
Sino-Tibetan relations during the Ming dynasty
Shih-Shan Henry Tsai writes that the Yongle Emperor sent his eunuch Yang Sanbao into Tibet in 1413 to gain the allegiance of various Tibetan princes, while the
Yongle Emperor paid a small fortune in return gifts for tributes in order to maintain the loyalty of neighboring vassal states such as Nepal and Tibet. However,
Van Praag states that Tibetan rulers upheld their own separate relations with the kingdoms of Nepal and Kashmir, and at times "engaged in armed confrontation
with them."
</item 20>
=== END ITEM id=32c3538bd0c7d40a ===

=== ITEM id=7ba43f3d2931f5d8 ===
Gold sentences and facts:
Sentence 0: Abul Kalam Azad expressed concern over the likelihood of violent riots, to which Mountbatten replied:At least on this question I shall give you complete assurance. I shall see to it that there is no bloodshed and riot. I am a soldier and not a civilian. Once the partition is accepted in principle, I shall issue orders to see that there are no communal disturbances anywhere in the country. If there should be the slightest agitation, I shall adopt the sternest measures to nip the trouble in the bud. Jagmohan has stated that this and what followed shows the "glaring" "failure of the government machinery".On 3 June 1947, the partition plan was accepted by the Congress Working Committee. Boloji states that in Punjab there were no riots but there was communal tension, while Gandhi was reportedly isolated by Nehru and Patel and observed maun vrat (day of silence). Mountbatten visited Gandhi and said he hoped that he would not oppose the partition, to which Gandhi wrote the reply: "Have I ever opposed you?"Within British India, the border between India and Pakistan (the Radcliffe Line) was determined by a British Government-commissioned report prepared under the chairmanship of a London barrister, Sir Cyril Radcliffe. Pakistan came into being with two non-contiguous enclaves, East Pakistan (today Bangladesh) and West Pakistan, separated geographically by India. India was formed out of the majority Hindu regions of British India, and Pakistan from the majority Muslim areas.
  Fact 0.0: Abul Kalam Azad expressed concern over the likelihood of violent riots.
  Fact 0.1: Mountbatten replied that on this question he would give complete assurance.
  Fact 0.2: Mountbatten said he would see to it that there is no bloodshed and riot.
  Fact 0.3: Mountbatten said he was a soldier and not a civilian.
  Fact 0.4: Mountbatten said that once partition was accepted in principle, he would issue orders to see there are no communal disturbances anywhere in the country.
  Fact 0.5: Mountbatten said that if there should be the slightest agitation, he would adopt the sternest measures to nip the trouble in the bud.
  Fact 0.6: Jagmohan has stated that this and what followed shows the "glaring" "failure of the government machinery".
  Fact 0.7: On 3 June 1947, the partition plan was accepted by the Congress Working Committee.
  Fact 0.8: Boloji states that in Punjab there were no riots but there was communal tension.
  Fact 0.9: Gandhi was reportedly isolated by Nehru and Patel.
  Fact 0.10: Gandhi observed maun vrat (day of silence).
  Fact 0.11: Mountbatten visited Gandhi and said he hoped Gandhi would not oppose the partition.
  Fact 0.12: Gandhi replied in writing: "Have I ever opposed you?"
  Fact 0.13: The Radcliffe Line, the border between India and Pakistan within British India, was determined by a British Government-commissioned report.
  Fact 0.14: The Radcliffe Line report was prepared under the chairmanship of Sir Cyril Radcliffe, a London barrister.
  Fact 0.15: Pakistan came into being with two non-contiguous enclaves: East Pakistan (today Bangladesh) and West Pakistan.
  Fact 0.16: East Pakistan and West Pakistan were separated geographically by India.
  Fact 0.17: India was formed out of the majority Hindu regions of British India.
  Fact 0.18: Pakistan was formed from the majority Muslim areas.
Sentence 1: Support for the U.S. cooled when America made clear its determination to invade Iraq in late 2002. Even so, many of the "coalition of the willing" countries that unconditionally supported the U.S.-led military action have sent troops to Afghanistan, particular neighboring Pakistan, which has disowned its earlier support for the Taliban and contributed tens of thousands of soldiers to the conflict. Pakistan was also engaged in the War in North-West Pakistan (Waziristan War). Supported by U.S. intelligence, Pakistan was attempting to remove the Taliban insurgency and al-Qaeda element from the northern tribal areas.
  Fact 1.0: Support for the U.S. cooled when America made clear its determination to invade Iraq in late 2002.
  Fact 1.1: Many of the "coalition of the willing" countries unconditionally supported the U.S.-led military action.
  Fact 1.2: Many of the "coalition of the willing" countries have sent troops to Afghanistan.
  Fact 1.3: Pakistan, a neighboring country, is among the coalition countries that have sent troops to Afghanistan.
  Fact 1.4: Pakistan has disowned its earlier support for the Taliban.
  Fact 1.5: Pakistan contributed tens of thousands of soldiers to the conflict in Afghanistan.
  Fact 1.6: Pakistan was engaged in the War in North-West Pakistan (Waziristan War).
  Fact 1.7: Supported by U.S. intelligence, Pakistan was attempting to remove the Taliban insurgency from the northern tribal areas.
  Fact 1.8: Supported by U.S. intelligence, Pakistan was attempting to remove the al-Qaeda element from the northern tribal areas.
Sentence 2: The word Hindu is derived from the Indo - Aryan and Sanskrit word Sindhu, which means ``a large body of water '', covering`` river, ocean''. It was used as the name of the Indus river and also referred to its tributaries. The actual term 'hindu' first occurs, states Gavin Flood, as ``a Persian geographical term for the people who lived beyond the river Indus (Sanskrit: Sindhu) '', more specifically in the 6th - century BCE inscription of Darius I. The Punjab region, called Sapta Sindhava in the Vedas, is called Hapta Hindu in Zend Avesta. The 6th - century BCE inscription of Darius I mentions the province of Hi (n) dush, referring to northwestern India. The people of India were referred to as Hinduvān (Hindus) and hindavī was used as the adjective for Indian in the 8th century text Chachnama. The term 'Hindu' in these ancient records is an ethno - geographical term and did not refer to a religion. The Arabic equivalent Al - Hind likewise referred to the country of India.
  Fact 2.0: The word Hindu is derived from the Indo-Aryan and Sanskrit word Sindhu.
  Fact 2.1: Sindhu means "a large body of water", covering "river, ocean".
  Fact 2.2: Sindhu was used as the name of the Indus river.
  Fact 2.3: Sindhu also referred to the Indus river's tributaries.
  Fact 2.4: Gavin Flood states the actual term 'hindu' first occurs as "a Persian geographical term for the people who lived beyond the river Indus (Sanskrit: Sindhu)".
  Fact 2.5: The term 'hindu' first occurs in the 6th-century BCE inscription of Darius I.
  Fact 2.6: The Punjab region, called Sapta Sindhava in the Vedas, is called Hapta Hindu in the Zend Avesta.
  Fact 2.7: The 6th-century BCE inscription of Darius I mentions the province of Hi(n)dush, referring to northwestern India.
  Fact 2.8: The people of India were referred to as Hinduvān (Hindus) in the 8th century text Chachnama.
  Fact 2.9: Hindavī was used as the adjective for Indian in the 8th century text Chachnama.
  Fact 2.10: The term 'Hindu' in these ancient records is an ethno-geographical term.
  Fact 2.11: The term 'Hindu' in these ancient records did not refer to a religion.
  Fact 2.12: The Arabic equivalent Al-Hind likewise referred to the country of India.

Retrieved items:
<item 1>
Egypt
Although Egypt was a majority Christian country before the 7th Century, after Islam arrived, the country was slowly Islamified to become a majority Muslim
country. Egypt emerged as a centre of politics and culture in the Muslim world. Under Anwar Sadat, Islam became the official state religion and Sharia the main
source of law. It is estimated that 15 million Egyptians follow Native Sufi orders, with the Sufi leadership asserting that the numbers are much greater as many
Egyptian Sufis are not officially registered with a Sufi order.
</item 1>

<item 2>
Germany
Most of the Muslims are Sunnis and Alevites from Turkey, but there are a small number of Shi'ites, Ahmadiyyas and other denominations.Other religions comprising
less than one per cent of Germany's population are Buddhism with 270,000 adherents, Judaism with 200,000 adherents, and Hinduism with some 100,000 adherents.
All other religious communities in Germany have fewer than 50,000 adherents each.
</item 2>

<item 3>
Abrahamic religions
The Abrahamic religions, also referred to collectively as Abrahamism, are a group of Semitic - originated religious communities of faith that claim descent from
the practices of the ancient Israelites and the worship of the God of Abraham. The term derives from a figure from the Bible known as Abraham. Abrahamic
religion was able to spread globally through Christianity being adopted by the Roman Empire in the 4th century and the Islamic Empire from the 7th century
onward. As a consequence, today the Abrahamic religions are one of the major divisions in comparative religion (along with Indian, Iranian, and East Asian
religions). Judaism, Christianity, and Islam are the largest Abrahamic religions in terms of numbers of adherents.
</item 3>

<item 4>
Partition of India
The Partition of India was the division of British India in 1947 which accompanied the creation of two independent dominions, India and Pakistan. The Dominion
of India is today the Republic of India, and the Dominion of Pakistan is today the Islamic Republic of Pakistan and the People's Republic of Bangladesh. The
partition involved the division of two provinces, Bengal and the Punjab, based on district-wise Hindu or Muslim majorities. The boundary demarcating India and
Pakistan became known as the Radcliffe Line. It also involved the division of the British Indian Army, the Royal Indian Navy, the Indian Civil Service, the
railways, and the central treasury, between the two new dominions. The partition was set forth in the Indian Independence Act 1947 and resulted in the
dissolution of the British Raj, as the British government there was called. The two self - governing countries of Pakistan and India legally came into existence
at midnight on 14 -- 15 August 1947.
</item 4>

<item 5>
Culture of India
According to the 2011 census, 79.8% of the population of India practice Hinduism. Islam (14.2%), Christianity (2.3%), Sikhism (1.7%), Buddhism (0.7%) and
Jainism (0.4%) are the other major religions followed by the people of India. Many tribal religions, such as Sarnaism, are found in India, though these have
been affected by major religions such as Hinduism, Buddhism, Islam and Christianity. Jainism, Zoroastrianism, Judaism, and the Bahá'í Faith are also influential
but their numbers are smaller. Atheism and agnostics also have visible influence in India, along with a self-ascribed tolerance to other faiths. According to a
study conducted by the Pew Research Centre, India will have world's largest populations of Hindus and Muslims by 2050. India is expected to have about 311
million Muslims making up around 19–20% of the population and yet about 1.3 billion Hindus are projected to live in India comprising around 76% of the
population.
</item 5>

<item 6>
History of India
Classical India refers to the period when much of the Indian subcontinent was reunited under the Gupta Empire (c. 320–550 CE). This period has been called the
Golden Age of India and was marked by extensive achievements in science, technology, engineering, art, dialectic, literature, logic, mathematics, astronomy,
religion, and philosophy that crystallized the elements of what is generally known as Hindu culture. The Hindu-Arabic numerals, a positional numeral system,
originated in India and was later transmitted to the West through the Arabs. Early Hindu numerals had only nine symbols, until 600 to 800 CE, when a symbol for
zero was developed for the numeral system. The peace and prosperity created under leadership of Guptas enabled the pursuit of scientific and artistic endeavors
in India.
</item 6>

<item 7>
2011 Census of India
The religious data on India Census 2011 was released by the Government of India on 25 August 2015. Hindus are 79.8% (966.3 million), while Muslims are 14.23%
(172.2 million) in India. and Christians are 2.30% (28.7 million). According to the 2011 Census of India, there are 57,264 Parsis in India. For the first time,
a ``No religion ''category was added in the 2011 census. 2.87 million were classified as people belonging to`` No Religion'' in India in the 2011 census 0.24%
of India's population of 1.21 billion. Given below is the decade - by - decade religious composition of India until the 2011 census. There are six religions in
India that have been awarded ``National Minority ''status - Muslims, Christians, Sikhs, Jains, Buddhists and Parsis. Sunnis, Shias, Bohras, Agakhanis and
Ahmadiyyas were identified as sects of Islam in India.
</item 7>

<item 8>
History of India
Like other settled, agrarian societies in history, those in the Indian subcontinent have been attacked by nomadic tribes throughout its long history. In
evaluating the impact of Islam on the sub-continent, one must note that the northwestern sub-continent was a frequent target of tribes raiding from Central
Asia. In that sense, the Muslim intrusions and later Muslim invasions were not dissimilar to those of the earlier invasions during the 1st millennium. What does
however, make the Muslim intrusions and later Muslim invasions different is that unlike the preceding invaders who assimilated into the prevalent social system,
the successful Muslim conquerors retained their Islamic identity and created new legal and administrative systems that challenged and usually in many cases
superseded the existing systems of social conduct and ethics, even influencing the non-Muslim rivals and common masses to a large extent, though non-Muslim
population was left to their own laws and customs. They also introduced new cultural codes that in some ways were very different from the existing cultural
codes. This led to the rise of a new Indian culture which was mixed in nature, though different from both the ancient Indian culture and later westernized
modern Indian culture.
</item 8>

<item 9>
Partition of India
"Within British India, the border between India and Pakistan (the Radcliffe Line) was determined by a British Government-commissioned report prepared under the
chairmanship of a London barrister, Sir Cyril Radcliffe. Pakistan came into being with two non-contiguous enclaves, East Pakistan (today Bangladesh) and West
Pakistan, separated geographically by India. India was formed out of the majority Hindu regions of British India, and Pakistan from the majority Muslim areas.
</item 9>

<item 10>
Islam in India
Islam arrived in North India in the 12th century via the Turkic invasions and has since become a part of India's religious and cultural heritage. Over the
centuries, there has been significant integration of Hindu and Muslim cultures across India and Muslims have played a notable role in economics, politics, and
culture of India.
</item 10>

<item 11>
Muslim world
The term Muslim world, also known as Islamic world and the Ummah (Arabic: أمة‎, meaning "nation" or "community") has different meanings. In a religious sense,
the Islamic Ummah refers to those who adhere to the teachings of Islam, referred to as Muslims. In a cultural sense, the Muslim Ummah refers to Islamic
civilization, exclusive of non-Muslims living in that civilization. In a modern geopolitical sense, the term "Islamic Nation" usually refers collectively to
Muslim-majority countries, states, districts, or towns.
</item 11>

<item 12>
History of India
At the same time it must be noted that overwhelming majority of Muslims in India are Indian natives converted to Islam. This factor also played an important
role in the synthesis of cultures.
</item 12>

<item 13>
Islam in India
Islam (Arabic: الإسلام) is the second-largest religion in India, with 14.2% of the country's population or approx. 200 million people identifying as adherents
of Islam (2018 estimate). It makes India the country with the largest Muslim population outside Muslim-majority countries. The majority of Indian Muslims belong
to the Sunni sect of Islam. The religion first arrived at the western coast of India when Arab traders as early as the 7th century CE came to coastal Malabar
and Konkan-Gujarat. Cheraman Juma Mosque in Kerala is thought to be the first mosque in India, built in 629 CE by Malik Deenar. Following an expedition by the
governor of Bahrain to Bharuch in the 7th century CE, immigrant Arab and Persian trading communities from South Arabia and the Persian Gulf began settling in
coastal Gujarat. Ismaili Shia Islam was introduced to Gujarat in the second half of the 11th century, when Fatimid Imam Al-Mustansir Billah sent missionaries to
Gujarat in 467 AH/1073 CE.
</item 13>

<item 14>
History of India
The subsequent Slave dynasty of Delhi managed to conquer large areas of northern India, while the Khilji dynasty conquered most of central India but were
ultimately unsuccessful in conquering and uniting the subcontinent. The Sultanate ushered in a period of Indian cultural renaissance. The resulting
"Indo-Muslim" fusion of cultures left lasting syncretic monuments in architecture, music, literature, religion, and clothing. It is surmised that the language
of Urdu (literally meaning "horde" or "camp" in various Turkic dialects) was born during the Delhi Sultanate period as a result of the intermingling of the
local speakers of Sanskritic Prakrits with immigrants speaking Persian, Turkic, and Arabic under the Muslim rulers. The Delhi Sultanate is the only Indo-Islamic
empire to enthrone one of the few female rulers in India, Razia Sultana (1236–1240).
</item 14>

<item 15>
Hinduism in India
Hinduism is the largest religion in India, with 81.2% of the population identifying themselves as Hindus, that accounts for 1.2 billion Hindus in India as of
National Census of India, while 12.2% of the population follow Islam and the remaining 6.6% adhere to other religions (such as Christianity, Sikhism, Buddhism,
Jainism, various indigenous ethnically - bound faiths, Atheism and Irreligion). The vast majority of Hindus in India belong to Shaivite and Vaishnavite
denominations. India is one of the three countries in the world (Nepal and Mauritius being the other two) where Hinduism is the majority.
</item 15>

<item 16>
Partition of India
The Partition of India was the division of British India in 1947 which accompanied the creation of two independent dominions, India and Pakistan. The Dominion
of India is today the Republic of India, and the Dominion of Pakistan is today the Islamic Republic of Pakistan and the People's Republic of Bangladesh. The
partition involved the division of three provinces, Assam, Bengal and the Punjab, based on district - wide Hindu or Muslim majorities. The boundary demarcating
India and Pakistan became known as the Radcliffe Line. It also involved the division of the British Indian Army, the Royal Indian Navy, the Indian Civil
Service, the railways, and the central treasury, between the two new dominions. The partition was set forth in the Indian Independence Act 1947 and resulted in
the dissolution of the British Raj, as the British government there was called. The two self - governing countries of Pakistan and India legally came into
existence at midnight on 14 -- 15 August 1947.
</item 16>

<item 17>
Muslim world
More than 20% of the world's population is Muslim. Current estimates conclude that the number of Muslims in the world is around 1,5 billion. Muslims are the
majority in 49 countries, they speak hundreds of languages and come from diverse ethnic backgrounds. Major languages spoken by Muslims include Arabic, Urdu,
Bengali, Punjabi, Malay, Javanese, Sundanese, Swahili, Hausa, Fula, Berber, Tuareg, Somali, Albanian, Bosnian, Russian, Turkish, Azeri, Kazakh, Uzbek, Tatar,
Persian, Kurdish, Pashto, Balochi, Sindhi and Kashmiri, among many others.
</item 17>

<item 18>
History of India
Muslim rule started in parts of north India in the 13th century when the Delhi Sultanate was founded in 1206 CE by the Central Asian Turks. The Delhi Sultanate
ruled the major part of northern India in the early 14th century, but declined in the late 14th century when several powerful Hindu states such as the
Vijayanagara Empire, Gajapati Kingdom, Ahom Kingdom, as well as Rajput dynasties and states, such as Mewar dynasty, emerged. The 15th century saw the emergence
of Sikhism. In the 16th century, Mughals came from Central Asia and gradually covered most of India. The Mughal Empire suffered a gradual decline in the early
18th century, which provided opportunities for the Maratha Empire, Sikh Empire and Mysore Kingdom to exercise control over large areas of the subcontinent.
</item 18>

<item 19>
2011 Census of India
As per 2011 census, six major faiths - Hindus, Muslims, Christians, Sikhs, Buddhists, Jains make up over 99.4% of India's 1.21 billion population, while`` other
religions, persuasions'' (ORP) count is 8.2 million. Among the ORP faiths, six faiths - 4.957 million - strong Sarnaism, 1.026 million - strong Gond, 506,000 -
strong Sari, Donyi - Polo (302,000) in Arunachal Pradesh, Sanamahism (222,000) in Manipur, Khasi (138,000) in Meghalaya dominate. Maharashtra is having the
highest number of atheists in the country with 9,652 such people, followed by Kerala.
</item 19>

<item 20>
Hindus
The word Hindu is derived from the Indo - Aryan and Sanskrit word Sindhu, which means ``a large body of water '', covering`` river, ocean''. It was used as the
name of the Indus river and also referred to its tributaries. The actual term 'hindu' first occurs, states Gavin Flood, as ``a Persian geographical term for the
people who lived beyond the river Indus (Sanskrit: Sindhu) '', more specifically in the 6th - century BCE inscription of Darius I. The Punjab region, called
Sapta Sindhava in the Vedas, is called Hapta Hindu in Zend Avesta. The 6th - century BCE inscription of Darius I mentions the province of Hi (n) dush, referring
to northwestern India. The people of India were referred to as Hinduvān (Hindus) and hindavī was used as the adjective for Indian in the 8th century text
Chachnama. The term 'Hindu' in these ancient records is an ethno - geographical term and did not refer to a religion. The Arabic equivalent Al - Hind likewise
referred to the country of India.
</item 20>
=== END ITEM id=7ba43f3d2931f5d8 ===

=== ITEM id=e32529c80c0cee5d ===
Gold sentences and facts:
Sentence 0: The discovery of new maritime trade routes by Western European states allowed them to avoid the Ottoman trade monopoly. The Portuguese discovery of the Cape of Good Hope in 1488 initiated a series of Ottoman-Portuguese naval wars in the Indian Ocean throughout the 16th century. The Somali Muslim Ajuran Empire, allied with the Ottomans, defied the Portuguese economic monopoly in the Indian Ocean by employing a new coinage which followed the Ottoman pattern, thus proclaiming an attitude of economic independence in regard to the Portuguese.
  Fact 0.0: The discovery of new maritime trade routes by Western European states allowed them to avoid the Ottoman trade monopoly.
  Fact 0.1: The Portuguese discovered the Cape of Good Hope in 1488.
  Fact 0.2: The Portuguese discovery of the Cape of Good Hope initiated a series of Ottoman-Portuguese naval wars in the Indian Ocean.
  Fact 0.3: The Ottoman-Portuguese naval wars in the Indian Ocean occurred throughout the 16th century.
  Fact 0.4: The Somali Muslim Ajuran Empire was allied with the Ottomans.
  Fact 0.5: The Ajuran Empire defied the Portuguese economic monopoly in the Indian Ocean.
  Fact 0.6: The Ajuran Empire defied the Portuguese monopoly by employing a new coinage which followed the Ottoman pattern.
  Fact 0.7: The new coinage proclaimed an attitude of economic independence in regard to the Portuguese.
Sentence 1: The dynasty regrouped and defeated the Portuguese in 1613 and Siam in 1614. It restored a smaller, more manageable kingdom, encompassing Lower Myanmar, Upper Myanmar, Shan states, Lan Na and upper Tenasserim. The Restored Toungoo kings created a legal and political framework whose basic features would continue well into the 19th century. The crown completely replaced the hereditary chieftainships with appointed governorships in the entire Irrawaddy valley, and greatly reduced the hereditary rights of Shan chiefs. Its trade and secular administrative reforms built a prosperous economy for more than 80 years. From the 1720s onward, the kingdom was beset with repeated Meithei raids into Upper Myanmar and a nagging rebellion in Lan Na. In 1740, the Mon of Lower Myanmar founded the Restored Hanthawaddy Kingdom. Hanthawaddy forces sacked Ava in 1752, ending the 266-year-old Toungoo Dynasty.
  Fact 1.0: The dynasty regrouped and defeated the Portuguese in 1613.
  Fact 1.1: The dynasty defeated Siam in 1614.
  Fact 1.2: The dynasty restored a smaller, more manageable kingdom.
  Fact 1.3: The restored kingdom encompassed Lower Myanmar, Upper Myanmar, Shan states, Lan Na and upper Tenasserim.
  Fact 1.4: The Restored Toungoo kings created a legal and political framework.
  Fact 1.5: The basic features of the Restored Toungoo kings' framework would continue well into the 19th century.
  Fact 1.6: The crown completely replaced the hereditary chieftainships with appointed governorships in the entire Irrawaddy valley.
  Fact 1.7: The crown greatly reduced the hereditary rights of Shan chiefs.
  Fact 1.8: The kingdom's trade and secular administrative reforms built a prosperous economy for more than 80 years.
  Fact 1.9: From the 1720s onward, the kingdom was beset with repeated Meithei raids into Upper Myanmar.
  Fact 1.10: From the 1720s onward, the kingdom was beset with a nagging rebellion in Lan Na.
  Fact 1.11: In 1740, the Mon of Lower Myanmar founded the Restored Hanthawaddy Kingdom.
  Fact 1.12: Hanthawaddy forces sacked Ava in 1752.
  Fact 1.13: The sacking of Ava in 1752 ended the 266-year-old Toungoo Dynasty.
Sentence 2: Myanmar (also known as Burma) is the northwestern-most country of mainland Southeast Asia, bordering China, India, Bangladesh, Thailand and Laos. It lies along the Indian and Eurasian Plates, to the southeast of the Himalayas. To its west is the Bay of Bengal and to its south is the Andaman Sea. It is strategically located near major Indian Ocean shipping lanes.
  Fact 2.0: Myanmar, also known as Burma, is the northwestern-most country of mainland Southeast Asia.
  Fact 2.1: Myanmar borders China, India, Bangladesh, Thailand and Laos.
  Fact 2.2: Myanmar lies along the Indian and Eurasian Plates.
  Fact 2.3: Myanmar lies to the southeast of the Himalayas.
  Fact 2.4: Myanmar has the Bay of Bengal to its west.
  Fact 2.5: Myanmar has the Andaman Sea to its south.
  Fact 2.6: Myanmar is strategically located near major Indian Ocean shipping lanes.
Sentence 3: Viengthong is a district ("muang") of Houaphanh Province in northeastern Laos. It is the gateway to the Nam Et-Phou Louey National Protected Area (NPA), which is home to a number of endangered species including tigers. The park headquarters are in the town.
  Fact 3.0: Viengthong is a district ('muang') of Houaphanh Province in northeastern Laos.
  Fact 3.1: Viengthong is the gateway to the Nam Et-Phou Louey National Protected Area (NPA).
  Fact 3.2: The Nam Et-Phou Louey NPA is home to a number of endangered species, including tigers.
  Fact 3.3: The park headquarters are in the town.

Retrieved items:
<item 1>
Thailand
Thailand (/ ˈtaɪlænd / TY - land), officially the Kingdom of Thailand and formerly known as Siam (until 1939 and again from 1946 to 1948), is a country at the
centre of the Indochinese peninsula in Southeast Asia. It is bordered to the north by Myanmar and Laos, to the east by Laos and Cambodia, to the south by the
Gulf of Thailand and Malaysia, and to the west by the Andaman Sea and the southern extremity of Myanmar. Its maritime boundaries include Vietnam in the Gulf of
Thailand to the southeast, and Indonesia and India on the Andaman Sea to the southwest. The capital and largest city is Bangkok. With around 69 million people,
Thailand is the 20th-most - populous country in the world.
</item 1>

<item 2>
Somalis
The Somali flag is an ethnic flag conceived to represent ethnic Somalis. It was created in 1954 by the Somali scholar Mohammed Awale Liban, after he had been
selected by the labour trade union of the Trust Territory of Somalia to come up with a design. Upon independence in 1960, the flag was adopted as the national
flag of the nascent Somali Republic. The five-pointed Star of Unity in the flag's center represents the Somali ethnic group inhabiting the five territories in
Greater Somalia.
</item 2>

<item 3>
British Empire
Burma, which had been administered as part of the British Raj, and Sri Lanka gained their independence the following year in 1948. India, Pakistan and Sri Lanka
became members of the Commonwealth, while Burma chose not to join.
</item 3>

<item 4>
Somalis
Somali people in the Horn of Africa are divided among different countries (Somalia, Djibouti, Ethiopia, and northeastern Kenya) that were artificially and some
might say arbitrarily partitioned by the former imperial powers. Pan-Somalism is an ideology that advocates the unification of all ethnic Somalis once part of
Somali empires such as the Ajuran Empire, the Adal Sultanate, the Gobroon Dynasty and the Dervish State under one flag and one nation. The Siad Barre regime
actively promoted Pan-Somalism, which eventually led to the Ogaden War between Somalia on one side, and Ethiopia, Cuba and the Soviet Union on the other.
</item 4>

<item 5>
Ottoman Empire
The discovery of new maritime trade routes by Western European states allowed them to avoid the Ottoman trade monopoly. The Portuguese discovery of the Cape of
Good Hope in 1488 initiated a series of Ottoman-Portuguese naval wars in the Indian Ocean throughout the 16th century. The Somali Muslim Ajuran Empire, allied
with the Ottomans, defied the Portuguese economic monopoly in the Indian Ocean by employing a new coinage which followed the Ottoman pattern, thus proclaiming
an attitude of economic independence in regard to the Portuguese.
</item 5>

<item 6>
Somalis
In 1975, the most prominent government reforms regarding family law in a Muslim country were set in motion in the Somali Democratic Republic, which put women
and men, including husbands and wives, on complete equal footing. The 1975 Somali Family Law gave men and women equal division of property between the husband
and wife upon divorce and the exclusive right to control by each spouse over his or her personal property.
</item 6>

<item 7>
Somalis
The birth of Islam on the opposite side of Somalia's Red Sea coast meant that Somali merchants, sailors and expatriates living in the Arabian Peninsula
gradually came under the influence of the new religion through their converted Arab Muslim trading partners. With the migration of fleeing Muslim families from
the Islamic world to Somalia in the early centuries of Islam and the peaceful conversion of the Somali population by Somali Muslim scholars in the following
centuries, the ancient city-states eventually transformed into Islamic Mogadishu, Berbera, Zeila, Barawa and Merca, which were part of the Berberi civilization.
The city of Mogadishu came to be known as the City of Islam, and controlled the East African gold trade for several centuries.
</item 7>

<item 8>
Somalis
Following World War II, Britain retained control of both British Somaliland and Italian Somaliland as protectorates. In 1945, during the Potsdam Conference, the
United Nations granted Italy trusteeship of Italian Somaliland, but only under close supervision and on the condition — first proposed by the Somali Youth
League (SYL) and other nascent Somali political organizations, such as Hizbia Digil Mirifle Somali (HDMS) and the Somali National League (SNL) — that Somalia
achieve independence within ten years. British Somaliland remained a protectorate of Britain until 1960.
</item 8>

<item 9>
Somalis
A referendum was held in neighboring Djibouti (then known as French Somaliland) in 1958, on the eve of Somalia's independence in 1960, to decide whether or not
to join the Somali Republic or to remain with France. The referendum turned out in favour of a continued association with France, largely due to a combined yes
vote by the sizable Afar ethnic group and resident Europeans. There was also widespread vote rigging, with the French expelling thousands of Somalis before the
referendum reached the polls. The majority of those who voted no were Somalis who were strongly in favour of joining a united Somalia, as had been proposed by
Mahmoud Harbi, Vice President of the Government Council. Harbi was killed in a plane crash two years later. Djibouti finally gained its independence from France
in 1977, and Hassan Gouled Aptidon, a Somali who had campaigned for a yes vote in the referendum of 1958, eventually wound up as Djibouti's first president
(1977–1991).
</item 9>

<item 10>
Thailand
Thailand (/ ˈtaɪlænd / TY - land), officially the Kingdom of Thailand and formerly known as Siam, is a country at the center of the Southeast Asian Indochinese
peninsula composed of 76 provinces. At 513,120 km (198,120 sq mi) and over 68 million people, Thailand is the world's 50th largest country by total area and the
21st-most - populous country. The capital and largest city is Bangkok, a special administrative area. Thailand is bordered to the north by Myanmar and Laos, to
the east by Laos and Cambodia, to the south by the Gulf of Thailand and Malaysia, and to the west by the Andaman Sea and the southern extremity of Myanmar. Its
maritime boundaries include Vietnam in the Gulf of Thailand to the southeast, and Indonesia and India on the Andaman Sea to the southwest. Although nominally a
constitutional monarchy and parliamentary democracy, the most recent coup in 2014 established a de facto military dictatorship.
</item 10>
=== END ITEM id=e32529c80c0cee5d ===

=== ITEM id=07687ee0d0dd5dc7 ===
Gold sentences and facts:
Sentence 0: Hydrogen gas was first artificially produced in the early 16th century, via the mixing of metals with acids. In 1766–81, Henry Cavendish was the first to recognize that hydrogen gas was a discrete substance, and that it produces water when burned, a property which later gave it its name: in Greek, hydrogen means "water-former".
  Fact 0.0: Hydrogen gas was first artificially produced in the early 16th century.
  Fact 0.1: Hydrogen gas was artificially produced via the mixing of metals with acids.
  Fact 0.2: In 1766–81, Henry Cavendish was the first to recognize that hydrogen gas was a discrete substance.
  Fact 0.3: Henry Cavendish recognized that hydrogen gas produces water when burned.
  Fact 0.4: The property of hydrogen producing water when burned later gave hydrogen its name.
  Fact 0.5: In Greek, hydrogen means "water-former".
Sentence 1: The Cavendish Professorship is one of the senior faculty positions in physics at the University of Cambridge. It was founded on 9 February 1871 alongside the famous Cavendish Laboratory, which was completed three years later. William Cavendish, 7th Duke of Devonshire endowed both the professorship and laboratory in honor of his relative, chemist and physicist Henry Cavendish.
  Fact 1.0: The Cavendish Professorship is one of the senior faculty positions in physics at the University of Cambridge.
  Fact 1.1: The Cavendish Professorship was founded on 9 February 1871.
  Fact 1.2: The Cavendish Professorship was founded alongside the Cavendish Laboratory.
  Fact 1.3: The Cavendish Laboratory was completed three years after the professorship was founded.
  Fact 1.4: William Cavendish, 7th Duke of Devonshire, endowed both the Cavendish Professorship and the Cavendish Laboratory.
  Fact 1.5: William Cavendish, 7th Duke of Devonshire, endowed them in honor of his relative Henry Cavendish.
  Fact 1.6: Henry Cavendish was a chemist and physicist.

Retrieved items:
<item 1>
Hydrogen
Hydrogen poses a number of hazards to human safety, from potential detonations and fires when mixed with air to being an asphyxiant in its pure, oxygen-free
form. In addition, liquid hydrogen is a cryogen and presents dangers (such as frostbite) associated with very cold liquids. Hydrogen dissolves in many metals,
and, in addition to leaking out, may have adverse effects on them, such as hydrogen embrittlement, leading to cracks and explosions. Hydrogen gas leaking into
external air may spontaneously ignite. Moreover, hydrogen fire, while being extremely hot, is almost invisible, and thus can lead to accidental burns.
</item 1>

<item 2>
Vinko Dvořák
He studied mathematics and physics at the Charles University in Prague, and after graduating he became an assistant to professor Ernst Mach. After obtaining his
doctorate in Prague in 1873/1874 he came to Zagreb (at the time also part of Austria-Hungary) and founded the Physics Cabinet at the Faculty of Philosophy in
1875.
</item 2>

<item 3>
Hydrogen
The first hydrogen-filled balloon was invented by Jacques Charles in 1783. Hydrogen provided the lift for the first reliable form of air-travel following the
1852 invention of the first hydrogen-lifted airship by Henri Giffard. German count Ferdinand von Zeppelin promoted the idea of rigid airships lifted by hydrogen
that later were called Zeppelins; the first of which had its maiden flight in 1900. Regularly scheduled flights started in 1910 and by the outbreak of World War
I in August 1914, they had carried 35,000 passengers without a serious incident. Hydrogen-lifted airships were used as observation platforms and bombers during
the war.
</item 3>

<item 4>
Hydrogen
In 1671, Robert Boyle discovered and described the reaction between iron filings and dilute acids, which results in the production of hydrogen gas. In 1766,
Henry Cavendish was the first to recognize hydrogen gas as a discrete substance, by naming the gas from a metal-acid reaction "flammable air". He speculated
that "flammable air" was in fact identical to the hypothetical substance called "phlogiston" and further finding in 1781 that the gas produces water when
burned. He is usually given credit for its discovery as an element. In 1783, Antoine Lavoisier gave the element the name hydrogen (from the Greek ὑδρο- hydro
meaning "water" and -γενής genes meaning "creator") when he and Laplace reproduced Cavendish's finding that water is produced when hydrogen is burned.
</item 4>

<item 5>
Cavendish Professor of Physics
The Cavendish Professorship is one of the senior faculty positions in physics at the University of Cambridge. It was founded on 9 February 1871 alongside the
famous Cavendish Laboratory, which was completed three years later. William Cavendish, 7th Duke of Devonshire endowed both the professorship and laboratory in
honor of his relative, chemist and physicist Henry Cavendish.
</item 5>

<item 6>
Thomas Cavendish
Sir Thomas Cavendish (19 September 1560 – May 1592) was an English explorer and a privateer known as "The Navigator" because he was the first who deliberately
tried to emulate Sir Francis Drake and raid the Spanish towns and ships in the Pacific and return by circumnavigating the globe. While members of Magellan's,
Loaisa's, Drake's, and Loyola's expeditions had preceded Cavendish in circumnavigating the globe, it had not been their intent at the outset. His first trip and
successful circumnavigation made him rich from captured Spanish gold, silk and treasure from the Pacific and the Philippines. His richest prize was the captured
600 ton sailing ship the Manila Galleon "Santa Ana" (also called "Santa Anna"). He was knighted by Queen Elizabeth I of England after his return. He later set
out for a second raiding and circumnavigation trip but was not as fortunate and died at sea at the age of 31.
</item 6>

<item 7>
Hydrogen
Throughout the universe, hydrogen is mostly found in the atomic and plasma states whose properties are quite different from molecular hydrogen. As a plasma,
hydrogen's electron and proton are not bound together, resulting in very high electrical conductivity and high emissivity (producing the light from the Sun and
other stars). The charged particles are highly influenced by magnetic and electric fields. For example, in the solar wind they interact with the Earth's
magnetosphere giving rise to Birkeland currents and the aurora. Hydrogen is found in the neutral atomic state in the interstellar medium. The large amount of
neutral hydrogen found in the damped Lyman-alpha systems is thought to dominate the cosmological baryonic density of the Universe up to redshift z=4.
</item 7>

<item 8>
Hydrogen
Hydrogen gas was first artificially produced in the early 16th century, via the mixing of metals with acids. In 1766–81, Henry Cavendish was the first to
recognize that hydrogen gas was a discrete substance, and that it produces water when burned, a property which later gave it its name: in Greek, hydrogen means
"water-former".
</item 8>

<item 9>
Henry Cavendish
Henry Cavendish was born on 10 October 1731 in Nice, where his family was living at the time. His mother was Lady Anne de Grey, fourth daughter of Henry Grey,
1st Duke of Kent, and his father was Lord Charles Cavendish, the third son of William Cavendish, 2nd Duke of Devonshire. The family traced its lineage across
eight centuries to Norman times, and was closely connected to many aristocratic families of Great Britain. Henry's mother died in 1733, three months after the
birth of her second son, Frederick, and shortly before Henry's second birthday, leaving Lord Charles Cavendish to bring up his two sons. Cavendish was styles as
"The Honourable Henry Cavendish".From the age of 11 Henry attended Newcome's School, a private school near London. At the age of 18 (on 24 November 1748) he
entered the University of Cambridge in St Peter's College, now known as Peterhouse, but left three years later on 23 February 1751 without taking a degree (at
the time, a common practice). He then lived with his father in London, where he soon had his own laboratory.
</item 9>

<item 10>
Oxygen
Oxygen was discovered independently by Carl Wilhelm Scheele, in Uppsala, in 1773 or earlier, and Joseph Priestley in Wiltshire, in 1774, but Priestley is often
given priority because his work was published first. The name oxygen was coined in 1777 by Antoine Lavoisier, whose experiments with oxygen helped to discredit
the then-popular phlogiston theory of combustion and corrosion. Its name derives from the Greek roots ὀξύς oxys, "acid", literally "sharp", referring to the
sour taste of acids and -γενής -genes, "producer", literally "begetter", because at the time of naming, it was mistakenly thought that all acids required oxygen
in their composition. Common uses of oxygen includes the production cycle of steel, plastics and textiles, brazing, welding and cutting of steels and other
metals, rocket propellant, in oxygen therapy and life support systems in aircraft, submarines, spaceflight and diving.
</item 10>
=== END ITEM id=07687ee0d0dd5dc7 ===

=== ITEM id=64809173847c6e93 ===
Gold sentences and facts:
Sentence 0: Lawrence Hilton - Jacobs - Joseph Jackson Angela Bassett - Katherine Jackson Holly Robinson Peete - Diana Ross Margaret Avery - Martha Scruse Billy Dee Williams - Berry Gordy Vanessa Williams - Suzanne de Passe Wylie Draper - Michael Jackson Abolade David Olatunde - Michael Jackson (baby) Alex Burrall - Michael Jackson (ages 6 -- 8) Jason Weaver - Michael Jackson (ages 9 -- 14) Colin Steele - Jermaine Jackson Jermaine Jackson II - Jermaine Jackson (ages 10 -- 17) Terrence Howard - Jackie Jackson Bumper Robinson - Jackie Jackson (ages 12 -- 16) Monica Calhoun - Rebbie Jackson Ebonie Smith - La Toya Jackson Kelli Martin - La Toya Jackson (ages 8 -- 10) Angel Vargas - Tito Jackson Shakiem Jamar Evans - Tito Jackson (ages 11 -- 15) Maya Nicole Johnson - Janet Jackson Monica Allison - Hazel Gordy Robert Redcross - Randy Jackson Nicolas Phillips - Randy Jackson (age 7 - 9) Marcus Maurice - Marlon Jackson Floyd Myers, Jr. - Marlon Jackson (age 7 - 9) Jacen Wilkerson - Marlon Jackson (ages 10 -- 15)
  Fact 0.0: Lawrence Hilton-Jacobs played Joseph Jackson.
  Fact 0.1: Angela Bassett played Katherine Jackson.
  Fact 0.2: Holly Robinson Peete played Diana Ross.
  Fact 0.3: Margaret Avery played Martha Scruse.
  Fact 0.4: Billy Dee Williams played Berry Gordy.
  Fact 0.5: Vanessa Williams played Suzanne de Passe.
  Fact 0.6: Wylie Draper played Michael Jackson.
  Fact 0.7: Abolade David Olatunde played Michael Jackson (baby).
  Fact 0.8: Alex Burrall played Michael Jackson (ages 6-8).
  Fact 0.9: Jason Weaver played Michael Jackson (ages 9-14).
  Fact 0.10: Colin Steele played Jermaine Jackson.
  Fact 0.11: Jermaine Jackson II played Jermaine Jackson (ages 10-17).
  Fact 0.12: Terrence Howard played Jackie Jackson.
  Fact 0.13: Bumper Robinson played Jackie Jackson (ages 12-16).
  Fact 0.14: Monica Calhoun played Rebbie Jackson.
  Fact 0.15: Ebonie Smith played La Toya Jackson.
  Fact 0.16: Kelli Martin played La Toya Jackson (ages 8-10).
  Fact 0.17: Angel Vargas played Tito Jackson.
  Fact 0.18: Shakiem Jamar Evans played Tito Jackson (ages 11-15).
  Fact 0.19: Maya Nicole Johnson played Janet Jackson.
  Fact 0.20: Monica Allison played Hazel Gordy.
  Fact 0.21: Robert Redcross played Randy Jackson.
  Fact 0.22: Nicolas Phillips played Randy Jackson (age 7-9).
  Fact 0.23: Marcus Maurice played Marlon Jackson.
  Fact 0.24: Floyd Myers, Jr. played Marlon Jackson (age 7-9).
  Fact 0.25: Jacen Wilkerson played Marlon Jackson (ages 10-15).
Sentence 1: Anthology is a compilation of Motown hits by pop and R&B singer Michael Jackson with additional hits by The Jackson 5 and rare, unreleased material from 1973. The album was originally released in the U.S. on November 14, 1986 and re-released on November 8, 1995 and has sold three million copies worldwide.
  Fact 1.0: Anthology is a compilation of Motown hits by pop and R&B singer Michael Jackson.
  Fact 1.1: Anthology includes additional hits by The Jackson 5.
  Fact 1.2: Anthology includes rare, unreleased material from 1973.
  Fact 1.3: Anthology was originally released in the U.S. on November 14, 1986.
  Fact 1.4: Anthology was re-released on November 8, 1995.
  Fact 1.5: Anthology has sold three million copies worldwide.
Sentence 2: ``Is She Really Going Out with Him? ''is the first single released by British musician Joe Jackson in September 1978. The track, which was to achieve greater commercial success when reissued in 1979, was included on Jackson's debut album, Look Sharp!.
  Fact 2.0: 'Is She Really Going Out with Him?' is the first single released by British musician Joe Jackson in September 1978.
  Fact 2.1: The track 'Is She Really Going Out with Him?' was to achieve greater commercial success when reissued in 1979.
  Fact 2.2: The track 'Is She Really Going Out with Him?' was included on Jackson's debut album, Look Sharp!

Retrieved items:
<item 1>
If You See Him/If You See Her
``If You See Him / If You See Her ''is a song written by Terry McBride, Jennifer Kimball and Tommy Lee James, and recorded by American country music artist Reba
McEntire, along with the duo Brooks & Dunn. It served as the title track to each artist's respective 1998 albums (If You See Him for Reba, and If You See Her
for Brooks & Dunn), both released on June 2 of that year. The song was concurrently promoted and distributed by both artists' labels: MCA Nashville and Arista
Nashville, then the respective labels for McEntire and Brooks & Dunn. It is the only single to feature both Kix Brooks & Ronnie Dunn on vocals.
</item 1>

<item 2>
The One That Got Away (Katy Perry song)
Rob Sheffield from Rolling Stone stated that when Perry sings,' I was June, and you were my Johnny Cash, '`` it's understood that she's thinking of the scrubbed
- up Hollywood version of June and Johnny, from Walk the Line.'' In 2017, the singer revealed that ``The One That Got Away ''was about Josh Groban.
</item 2>

<item 3>
The Broadway Album
The Broadway Album is the twenty-fourth studio album by director, composer, actress and singer Barbra Streisand, released by Columbia Records on November 5,
1985. Consisting mainly of classic show tunes, the album marked a major shift in Streisand's career. She had spent ten years appearing in musicals and singing
standards on her albums in the 1960s. Beginning with the album "Stoney End" in 1971 and ending with the album "Emotion" in 1984, Streisand sang mostly rock,
pop, folk, and disco-oriented songs for Columbia records. Noted Broadway composer Stephen Sondheim personally penned additional lyrics for the songs "Putting It
Together" and "Send in the Clowns" on request of the singer. The album, originally released on the Columbia label and subsequently re-released by Columbia and
Sony Records, was a critical and commercial success. First certified gold by the RIAA on January 13, 1986, it reached four times platinum on January 31, 1995.
</item 3>

<item 4>
Streets of Fire
E.G. Daily who played Baby Doll says it was ``a very frustrating thing for me ''to not sing in the film`` Because Diane Lane was singing, and I remember
thinking, ``Ah!'' It was so frustrating for me. It was painful. Because I wanted to be on that stage singing with those guys... But back then I always played
those quirky characters. I did n't get those fancy leads. I got those best friend of the leads, quirky, funny characters. Hookers with a heart of gold. Weirdos.
''
</item 4>

<item 5>
You're Still the One
It depicts Twain on a beach at night and features model John Devoe, who later appeared in her video for ``That Do n't Impress Me Much ''. The video received
heavy rotation, it was Twain's first video to be played on non-country - specific stations such as MTV, VH1, and MuchMusic. The video won awards at the
Billboard Music Video Awards, VH1 Viewer's Choice Awards, and was nominated for an MTV Video Music Award. Two versions of the video were made, one with the
'Original Album Version', released to country channels, and the 'International Version' released to pop and international stations. The 'International Version'
of the video is available on Twain's DVD The Platinum Collection.
</item 5>

<item 6>
The Joey Heatherton Album
The Joey Heatherton Album is a 1972 album by Joey Heatherton. Her cover of the 1957 Ferlin Husky song "Gone" became a minor hit, but the album didn't do
particularly well. Tony Scotti and Tommy Oliver produced and arranged it. It was mixed by Michael Lloyd.
</item 6>

<item 7>
Is She Really Going Out with Him?
``Is She Really Going Out with Him? ''is the first single released by British musician Joe Jackson in September 1978. The track, which was to achieve greater
commercial success when reissued in 1979, was included on Jackson's debut album, Look Sharp!.
</item 7>

<item 8>
She's a Woman
``She's a Woman ''has been described as an example of the rock and roll and rhythm and blues genres. The song, penned mainly by Paul McCartney (Lennon helped
with the lyric and bridge) was his attempt at imitating the vocal style of Little Richard. This is why the song is in such a high register, even for McCartney's
tenor range. Some takes of the song (especially recordings of live concerts) feature an extended outro.
</item 8>

<item 9>
She's Out of My Life
``She's Out of My Life ''is a song written by American songwriter Tom Bahler and performed by American recording artist Michael Jackson. Although it has been
claimed that Bahler wrote the song about Karen Carpenter, Bahler stated,`` The fact is, I had already written that song by the time Karen and I became romantic.
That song was written more about Rhonda Rivera... Rhonda and I had been together for two years, and it was after we broke up that I started dating Karen.'' The
song has been covered by a variety of artists, including Patti LaBelle, Ginuwine, 98 °, S Club 7, Barbara Mandrell, Daniel Evans, Nina, Willie Nelson, Josh
Groban, and Karel Gott.
</item 9>

<item 10>
She Did It
"She Did It" is a song written and originally recorded by Eric Carmen in 1977. Carmen's single was a Top 40 hit on the "Billboard" Hot 100 chart, reaching
number 23. "She Did It" was covered in 1981 by actor and singer Michael Damian, who reached number 69 on the Hot 100 with his version.
</item 10>
=== END ITEM id=64809173847c6e93 ===

=== ITEM id=1a76e6388a47b32f ===
Gold sentences and facts:
Sentence 0: Myanmar (also known as Burma) is the northwestern-most country of mainland Southeast Asia, bordering China, India, Bangladesh, Thailand and Laos. It lies along the Indian and Eurasian Plates, to the southeast of the Himalayas. To its west is the Bay of Bengal and to its south is the Andaman Sea. It is strategically located near major Indian Ocean shipping lanes.
  Fact 0.0: Myanmar is also known as Burma.
  Fact 0.1: Myanmar is the northwestern-most country of mainland Southeast Asia.
  Fact 0.2: Myanmar borders China, India, Bangladesh, Thailand and Laos.
  Fact 0.3: Myanmar lies along the Indian and Eurasian Plates.
  Fact 0.4: Myanmar lies to the southeast of the Himalayas.
  Fact 0.5: The Bay of Bengal lies to the west of Myanmar.
  Fact 0.6: The Andaman Sea lies to the south of Myanmar.
  Fact 0.7: Myanmar is strategically located near major Indian Ocean shipping lanes.
Sentence 1: For most of its independent years, the country has been engrossed in rampant ethnic strife and Burma's myriad ethnic groups have been involved in one of the world's longest-running ongoing civil wars. During this time, the United Nations and several other organisations have reported consistent and systematic human rights violations in the country. In 2011, the military junta was officially dissolved following a 2010 general election, and a nominally civilian government was installed. While former military leaders still wield enormous power in the country, Burmese Military have taken steps toward relinquishing control of the government. This, along with the release of Aung San Suu Kyi and political prisoners, has improved the country's human rights record and foreign relations, and has led to the easing of trade and other economic sanctions. There is, however, continuing criticism of the government's treatment of the Muslim Rohingya minority and its poor response to the religious clashes. In the landmark 2015 election, Aung San Suu Kyi's party won a majority in both houses, ending military rule.
  Fact 1.0: For most of its independent years, Burma has been engrossed in rampant ethnic strife.
  Fact 1.1: Burma's myriad ethnic groups have been involved in one of the world's longest-running ongoing civil wars.
  Fact 1.2: During this time, the United Nations and several other organisations have reported consistent and systematic human rights violations in the country.
  Fact 1.3: In 2011, the military junta was officially dissolved following a 2010 general election.
  Fact 1.4: In 2011, a nominally civilian government was installed in Burma.
  Fact 1.5: While former military leaders still wield enormous power in the country, Burmese Military have taken steps toward relinquishing control of the government.
  Fact 1.6: The release of Aung San Suu Kyi and political prisoners has improved the country's human rights record.
  Fact 1.7: The release of Aung San Suu Kyi and political prisoners has improved the country's foreign relations.
  Fact 1.8: The release of Aung San Suu Kyi and political prisoners has led to the easing of trade and other economic sanctions.
  Fact 1.9: There is continuing criticism of the government's treatment of the Muslim Rohingya minority.
  Fact 1.10: There is continuing criticism of the government's poor response to the religious clashes.
  Fact 1.11: In the landmark 2015 election, Aung San Suu Kyi's party won a majority in both houses.
  Fact 1.12: The 2015 election ended military rule.
Sentence 2: Of the 47 AFC member associations, a total of 44 teams entered the competition. The final tournament hosts Thailand decided to participate in qualification despite having automatically qualified for the final tournament.
  Fact 2.0: Of the 47 AFC member associations, a total of 44 teams entered the competition.
  Fact 2.1: The final tournament hosts Thailand decided to participate in qualification.
  Fact 2.2: Thailand had automatically qualified for the final tournament.
Sentence 3: A Don is a village in south-eastern Laos near the border with Vietnam. It is located in Kaleum District in Sekong Province.
  Fact 3.0: A Don is a village in south-eastern Laos.
  Fact 3.1: A Don is near the border with Vietnam.
  Fact 3.2: A Don is located in Kaleum District.
  Fact 3.3: A Don is located in Sekong Province.

Retrieved items:
<item 1>
Northeast (Vietnam)
The northern part junction with Vietnam-China border are the plateau (highland) turns from west to east are: Bắc Hà, Quản Bạ, Đồng Văn. Two first plateau has an
average elevation of 1000-1200m. Đồng Văn Plateau is 1600m. River and stream flowing through the plateau created a long and deep canyons. There are also some
small plain, which is Thất Khê, Lạng Sơn, Lộc Bình, Cao Bằng.
</item 1>

<item 2>
Ban Nampo
Ban Nampo is a village in Vientiane Province, Laos. It is located north along Route 13 from Vang Vieng, not far from the eastern bank of the Nam Song River. The
Nam Po River flows into the Nam Song to the south. To the north is the village of Pak Pok.
</item 2>

<item 3>
Ho Chi Minh trail
Hồ Chí Minh Trail Southeastern Laos Ho Chi Minh Trail, 1967 Type Logistical system Site information Controlled by National Liberation Front Site history Built
1959 -- 1975 In use 1959 -- 1975 Battles / wars Operation Barrel Roll Operation Steel Tiger Operation Tiger Hound Operation Commando Hunt Cambodian Incursion
Operation Lam Son 719 Ho Chi Minh Campaign Operation Left Jab Operation Honorable Dragon Operation Diamond Arrow Project Copper Operation Phiboonpol Operation
Sayasila Operation Bedrock Operation Thao La Operation Black Lion Garrison information Past commanders Võ Bẩm Phan Trọng Tuệ Đồng Sỹ Nguyên Hoàng Thế Thiện
Garrison 5,000 -- 60,000
</item 3>

<item 4>
Tham Non
Tham Non is a cave to the north of Vang Vieng, Laos. It is located in close proximity to the Nam Song River.
</item 4>

<item 5>
India–Pakistan border
Drafted and created based upon the Radcliffe line in 1947, the border, which divides Pakistan and India from each other, traverses a variety of terrains ranging
from major urban areas to inhospitable deserts. Since the independence of India and Pakistan (see British India), the border has been a site of numerous
conflicts and wars between each country, and is one of the most complex borders in the world. The border's total length is 2,900 km (1,800 mi), according to the
figures given by the PBS; it is also one of the most dangerous borders in the world, based on an article written in the Foreign Policy in 2011. It can be seen
from space at night due to the 150,000 flood lights installed by India on about 50 thousand poles.
</item 5>

<item 6>
Route 3 (Laos)
Route 3 is an important link in the north of Laos between China and Thailand. The 197 km route begins in the provincial capital Luang Namtha, Louang Namtha
Province, Laos. It runs southwestwards reaching the provincial capital of Ban Houayxay, Bokeo Province, on river Mekong. On completion of the Fourth Thai-Lao
Friendship Bridge it will end there. China is interested in improving traffic routes to Southeast Asia, to be financed with together with Thailand. China has
the main share in the expansion of highways in Laos. The Laotian section is part of the Kunming–Bangkok Expressway, which is part of the Asian Highway AH3.
</item 6>

<item 7>
That Dam
That Dam (Lao ທາດດຳ, meaning Black Stupa) is a large stupa located in Vientiane, Laos. Many Laotians believe it is inhabited by a seven-headed nāga who tried to
protect them from an invasion by the Siamese army in 1827.
</item 7>

<item 8>
A Don
A Don is a village in south-eastern Laos near the border with Vietnam. It is located in Kaleum District in Sekong Province.
</item 8>

<item 9>
Cả River
The Cả River (Laotian: Nam Khan, Vietnamese: Sông Cả or better known as sông Lam or Lam River wikt:蓝) is a river in mainland Southeast Asia. It originates in
the Loi Mountains of Laos, crossing Laos's Xiangkhouang Province, Vietnam's Nghệ An and Hà Tĩnh provinces and empties into the Gulf of Tonkin, on the North
Central Coast of Vietnam, after a 512 km journey. The Cả River zone is classified as 300 km by the Vietnam Geographical Survey. The Bến Thủy bridge, crossing
into Bến Thủy, Vinh, crosses the Cả River on its Cửa Hội estuary.
</item 9>

<item 10>
Indo-Pakistani wars and conflicts
The Kashmir issue has been the main cause, whether direct or indirect, of all major conflicts between the two countries with the exception of the Indo -
Pakistani War of 1971 where conflict originated due to turmoil in erstwhile East Pakistan (now Bangladesh).
</item 10>
=== END ITEM id=1a76e6388a47b32f ===
