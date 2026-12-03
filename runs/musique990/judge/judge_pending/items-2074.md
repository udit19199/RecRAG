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

This file has 3 items.

=== ITEM id=410b9d1db101eda5 ===
Gold sentences and facts:
Sentence 0: Despite this glowing message by the Emperor, Chan writes that a year later in 1446, the Ming court cut off all relations with the Karmapa hierarchs. Until then, the court was unaware that Deshin Shekpa had died in 1415. The Ming court had believed that the representatives of the Karma Kagyu who continued to visit the Ming capital were sent by the Karmapa.
  Fact 0.0: Despite the Emperor's glowing message, Chan writes that a year later, in 1446, the Ming court cut off all relations with the Karmapa hierarchs.
  Fact 0.1: Until 1446, the Ming court was unaware that Deshin Shekpa had died in 1415.
  Fact 0.2: The Ming court had believed that the representatives of the Karma Kagyu who continued to visit the Ming capital were sent by the Karmapa.
Sentence 1: During his travels beginning in 1403, Deshin Shekpa was induced by further exhortations by the Ming court to visit Nanjing by April 10, 1407. Norbu writes that the Yongle Emperor, following the tradition of Mongol emperors and their reverence for the Sakya lamas, showed an enormous amount of deference towards Deshin Shekpa. The Yongle Emperor came out of the palace in Nanjing to greet the Karmapa and did not require him to kowtow like a tributary vassal. According to Karma Thinley, the emperor gave the Karmapa the place of honor at his left, and on a higher throne than his own. Rossabi and others describe a similar arrangement made by Kublai Khan and the Sakya Phagpa lama, writing that Kublai would "sit on a lower platform than the Tibetan cleric" when receiving religious instructions from him.
  Fact 1.0: During his travels beginning in 1403, Deshin Shekpa was induced by further exhortations by the Ming court to visit Nanjing by April 10, 1407.
  Fact 1.1: Norbu writes that the Yongle Emperor, following the tradition of Mongol emperors and their reverence for the Sakya lamas, showed an enormous amount of deference towards Deshin Shekpa.
  Fact 1.2: The Yongle Emperor came out of the palace in Nanjing to greet the Karmapa.
  Fact 1.3: The Yongle Emperor did not require the Karmapa to kowtow like a tributary vassal.
  Fact 1.4: According to Karma Thinley, the emperor gave the Karmapa the place of honor at his left.
  Fact 1.5: According to Karma Thinley, the emperor gave the Karmapa a higher throne than his own.
  Fact 1.6: Rossabi and others describe a similar arrangement made by Kublai Khan and the Sakya Phagpa lama.
  Fact 1.7: Rossabi and others write that Kublai would 'sit on a lower platform than the Tibetan cleric' when receiving religious instructions from him.
Sentence 2: Yaxing Coach (Yangzhou Yaxing Motor Coach Co., Ltd) is a bus manufacturer based in Yangzhou, Jiangsu, China. It is a subsidiary of Jiangsu Yaxing that was founded in 1998. Buses are produced under the "Yaxing", "Yangtse（Yangzlv）", and more recently Asiastar brands.
  Fact 2.0: Yaxing Coach (Yangzhou Yaxing Motor Coach Co., Ltd) is a bus manufacturer based in Yangzhou, Jiangsu, China.
  Fact 2.1: Yaxing Coach is a subsidiary of Jiangsu Yaxing.
  Fact 2.2: Jiangsu Yaxing was founded in 1998.
  Fact 2.3: Yaxing Coach buses are produced under the 'Yaxing' brand.
  Fact 2.4: Yaxing Coach buses are produced under the 'Yangtse (Yangzlv)' brand.
  Fact 2.5: Yaxing Coach buses are more recently produced under the Asiastar brand.
Sentence 3: Archaeological discovery shows that "Nanjing Man" lived in more than 500 thousand years ago. Zun, a kind of wine vessel, was found to exist in Beiyinyangying culture of Nanjing in about 5000 years ago. In the late period of Shang dynasty, Taibo of Zhou came to Jiangnan and established Wu state, and the first stop is in Nanjing area according to some historians based on discoveries in Taowu and Hushu culture. According to legend,[which?] Fuchai, King of the State of Wu, founded a fort named Yecheng (冶城) in today's Nanjing area in 495 BC. Later in 473 BC, the State of Yue conquered Wu and constructed the fort of Yuecheng (越城) on the outskirts of the present-day Zhonghua Gate. In 333 BC, after eliminating the State of Yue, the State of Chu built Jinling Yi (金陵邑) in the western part of present-day Nanjing. It was renamed Moling (秣陵) during reign of Qin Shi Huang. Since then, the city experienced destruction and renewal many times.[citation needed] The area was successively part of Kuaiji, Zhang and Danyang prefectures in Qin and Han dynasty, and part of Yangzhou region which was established as the nation's 13 supervisory and administrative regions in the 5th year of Yuanfeng in Han dynasty (106 BC). Nanjing was later the capital city of Danyang Prefecture, and had been the capital city of Yangzhou for about 400 years from late Han to early Tang.
  Fact 3.0: Archaeological discovery shows that 'Nanjing Man' lived more than 500 thousand years ago.
  Fact 3.1: Zun, a kind of wine vessel, was found to exist in the Beiyinyangying culture of Nanjing about 5000 years ago.
  Fact 3.2: In the late Shang dynasty, Taibo of Zhou came to Jiangnan and established Wu state.
  Fact 3.3: According to some historians, based on discoveries in Taowu and Hushu culture, the first stop of Taibo of Zhou was in the Nanjing area.
  Fact 3.4: According to legend, Fuchai, King of the State of Wu, founded a fort named Yecheng (冶城) in today's Nanjing area in 495 BC.
  Fact 3.5: In 473 BC, the State of Yue conquered Wu.
  Fact 3.6: In 473 BC, the State of Yue constructed the fort of Yuecheng (越城) on the outskirts of the present-day Zhonghua Gate.
  Fact 3.7: In 333 BC, after eliminating the State of Yue, the State of Chu built Jinling Yi (金陵邑) in the western part of present-day Nanjing.
  Fact 3.8: Jinling Yi was renamed Moling (秣陵) during the reign of Qin Shi Huang.
  Fact 3.9: Since then, the city experienced destruction and renewal many times.
  Fact 3.10: The area was successively part of Kuaiji, Zhang and Danyang prefectures in the Qin and Han dynasties.
  Fact 3.11: The area was part of the Yangzhou region, which was established as one of the nation's 13 supervisory and administrative regions in the 5th year of Yuanfeng in the Han dynasty (106 BC).
  Fact 3.12: Nanjing was later the capital city of Danyang Prefecture.
  Fact 3.13: Nanjing had been the capital city of Yangzhou for about 400 years, from late Han to early Tang.

Retrieved items:
<item 1>
Nanjing
A monument to the huge human cost of some of the gigantic construction projects of the early Ming dynasty is the Yangshan Quarry (located some 15–20 km (9–12
mi) east of the walled city and Ming Xiaoling mausoleum), where a gigantic stele, cut on the orders of the Yongle Emperor, lies abandoned, just as it was left
600 years ago when it was understood it was impossible to move or complete it.
</item 1>

<item 2>
Sino-Tibetan relations during the Ming dynasty
Throughout the following month, the Yongle Emperor and his court showered the Karmapa with presents. At Linggu Temple in Nanjing, he presided over the religious
ceremonies for the Yongle Emperor's deceased parents, while twenty-two days of his stay were marked by religious miracles that were recorded in five languages
on a gigantic scroll that bore the Emperor's seal. During his stay in Nanjing, Deshin Shekpa was bestowed the title "Great Treasure Prince of Dharma" by the
Yongle Emperor. Elliot Sperling asserts that the Yongle Emperor, in bestowing Deshin Shekpa with the title of "King" and praising his mystical abilities and
miracles, was trying to build an alliance with the Karmapa as the Mongols had with the Sakya lamas, but Deshin Shekpa rejected the Yongle Emperor's offer. In
fact, this was the same title that Kublai Khan had offered the Sakya Phagpa lama, but Deshin Shekpa persuaded the Yongle Emperor to grant the title to religious
leaders of other Tibetan Buddhist sects.
</item 2>

<item 3>
Sino-Tibetan relations during the Ming dynasty
Shih-Shan Henry Tsai writes that the Yongle Emperor sent his eunuch Yang Sanbao into Tibet in 1413 to gain the allegiance of various Tibetan princes, while the
Yongle Emperor paid a small fortune in return gifts for tributes in order to maintain the loyalty of neighboring vassal states such as Nepal and Tibet. However,
Van Praag states that Tibetan rulers upheld their own separate relations with the kingdoms of Nepal and Kashmir, and at times "engaged in armed confrontation
with them."
</item 3>

<item 4>
Nanjing
Zhu Yousong, however, fared a lot worse than his ancestor Zhu Yuanzhang three centuries earlier. Beset by factional conflicts, his regime could not offer
effective resistance to Qing forces, when the Qing army, led by the Manchu prince Dodo approached Jiangnan the next spring. Days after Yangzhou fell to the
Manchus in late May 1645, the Hongguang Emperor fled Nanjing, and the imperial Ming Palace was looted by local residents. On June 6, Dodo's troops approached
Nanjing, and the commander of the city's garrison, Zhao the Earl of Xincheng, promptly surrendered the city to them. The Manchus soon ordered all male residents
of the city to shave their heads in the Manchu queue way. They requisitioned a large section of the city for the bannermen's cantonment, and destroyed the
former imperial Ming Palace, but otherwise the city was spared the mass murders and destruction that befell Yangzhou.
</item 4>

<item 5>
Sino-Tibetan relations during the Ming dynasty
Despite this glowing message by the Emperor, Chan writes that a year later in 1446, the Ming court cut off all relations with the Karmapa hierarchs. Until then,
the court was unaware that Deshin Shekpa had died in 1415. The Ming court had believed that the representatives of the Karma Kagyu who continued to visit the
Ming capital were sent by the Karmapa.
</item 5>

<item 6>
History of the Ming dynasty
After lying dormant and dilapidated for decades, the Grand Canal was restored under the Yongle Emperor's rule from 1411 -- 1415. The impetus for restoring the
canal was to solve the perennial problem of shipping grain north to Beijing. Shipping the annual 4,000,000 shi (one shi is equal to 107 liters) was made
difficult with an inefficient system of shipping grain through the East China Sea or by several different inland canals that necessitated the transferring of
grain onto several different barge types in the process, including shallow and deep - water barges. William Atwell quotes Ming dynasty sources that state the
amount of collected tax grain was actually 30 million shi (93 million bushels), much larger than what Brook notes. The Yongle Emperor commissioned some 165,000
workers to dredge the canal bed in western Shandong and built a series of fifteen canal locks. The reopening of the Grand Canal had implications for Nanjing as
well, as it was surpassed by the well - positioned city of Suzhou as the paramount commercial center of China.
</item 6>

<item 7>
Sino-Tibetan relations during the Ming dynasty
The Ming dynasty granted titles to lamas of schools such as the Karmapa Kargyu, but the latter had previously declined Mongol invitations to receive titles.
When the Ming Yongle Emperor invited Je Tsongkhapa (1357–1419), founder of the Gelug school, to come to the Ming court and pay tribute, the latter declined.
Wang and Nyima write that this was due to old age and physical weakness, and also because of efforts being made to build three major monasteries. Chen Qingying
states that Tsongkhapa wrote a letter to decline the Emperor's invitation, and in this reply, Tsongkhapa wrote:
</item 7>

<item 8>
Sino-Tibetan relations during the Ming dynasty
Even though the Gelug exchanged gifts with and sent missions to the Ming court up until the 1430s, the Gelug was not mentioned in the Mingshi or the Mingshi Lu.
On this, historian Li Tieh-tseng says of Tsongkhapa's refusal of Ming invitations to visit the Yongle Emperor's court:
</item 8>

<item 9>
Sino-Tibetan relations during the Ming dynasty
During the reign of the Jiajing Emperor (r. 1521–1567), the native Chinese ideology of Daoism was fully sponsored at the Ming court, while Tibetan Vajrayana and
even Chinese Buddhism were ignored or suppressed. Even the History of Ming states that the Tibetan lamas discontinued their trips to Ming China and its court at
this point. Grand Secretary Yang Tinghe under Jiajing was determined to break the eunuch influence at court which typified the Zhengde era, an example being the
costly escort of the eunuch Liu Yun as described above in his failed mission to Tibet. The court eunuchs were in favor of expanding and building new commercial
ties with foreign countries such as Portugal, which Zhengde deemed permissible since he had an affinity for foreign and exotic people.
</item 9>

<item 10>
Sino-Tibetan relations during the Ming dynasty
According to Chen, the Ming officer of Hezhou (modern day Linxia) informed the Hongwu Emperor that the general situation in Dbus and Gtsang "was under control,"
and so he suggested to the emperor that he offer the second Phagmodru ruler, Jamyang Shakya Gyaltsen, an official title. According to the Records of the
Founding Emperor, the Hongwu Emperor issued an edict granting the title "Initiation State Master" to Sagya Gyaincain, while the latter sent envoys to the Ming
court to hand over his jade seal of authority along with tribute of colored silk and satin, statues of the Buddha, Buddhist scriptures, and sarira.
</item 10>

<item 11>
Nanjing
The first emperor of the Ming dynasty, Zhu Yuanzhang (the Hongwu Emperor), who overthrew the Yuan dynasty, renamed the city Yingtian, rebuilt it, and made it
the dynastic capital in 1368. He constructed a 48 km (30 mi) long city wall around Yingtian, as well as a new Ming Palace complex, and government halls. It took
200,000 laborers 21 years to finish the project. The present-day City Wall of Nanjing was mainly built during that time and today it remains in good condition
and has been well preserved. It is among the longest surviving city walls in China. The Jianwen Emperor ruled from 1398 to 1402.
</item 11>

<item 12>
Sino-Tibetan relations during the Ming dynasty
In order to seek out the Karmapa, the Yongle Emperor dispatched his eunuch Hou Xian and the Buddhist monk Zhi Guang (d. 1435) to Tibet. Traveling to Lhasa
either through Qinghai or via the Silk Road to Khotan, Hou Xian and Zhi Guang did not return to Nanjing until 1407.
</item 12>

<item 13>
Nanjing
Over two centuries after the removal of the capital to Beijing, Nanjing was destined to become the capital of a Ming emperor one more time. After the fall of
Beijing to Li Zicheng's rebel forces and then to the Manchu-led Qing dynasty in the spring of 1644, the Ming prince Zhu Yousong was enthroned in Nanjing in June
1644 as the Hongguang Emperor. His short reign was described by later historians as the first reign of the so-called Southern Ming dynasty.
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
Emperor Yuan of Liang
Emperor Yuan of Liang () (16 September 508 – 27 January 555), personal name Xiao Yi (蕭繹), courtesy name Shicheng (世誠), nickname Qifu (七符), was an emperor of the
Chinese Liang Dynasty. After his father Emperor Wu and brother Emperor Jianwen were successively taken hostage and controlled by the rebel general Hou Jing,
Xiao Yi was largely viewed as the "de facto" leader of Liang, and after defeating Hou in 552 declared himself emperor. In 554, after offending Yuwen Tai, the
paramount general of rival Western Wei, Western Wei forces descended on and captured his capital Jiangling (江陵, in modern Jingzhou, Hubei), executing him and
instead declaring his nephew Xiao Cha (Emperor Xuan) the Emperor of Liang.
</item 15>

<item 16>
Sino-Tibetan relations during the Ming dynasty
A. Tom Grunfeld says that Tsongkhapa claimed ill health in his refusal to appear at the Ming court, while Rossabi adds that Tsongkhapa cited the "length and
arduousness of the journey" to China as another reason not to make an appearance. This first request by the Ming was made in 1407, but the Ming court sent
another embassy in 1413, this one led by the eunuch Hou Xian (候顯; fl. 1403–1427), which was again refused by Tsongkhapa. Rossabi writes that Tsongkhapa did not
want to entirely alienate the Ming court, so he sent his disciple Chosrje Shākya Yeshes to Nanjing in 1414 on his behalf, and upon his arrival in 1415 the
Yongle Emperor bestowed upon him the title of "State Teacher"—the same title earlier awarded the Phagmodrupa ruler of Tibet. The Xuande Emperor (r.
</item 16>

<item 17>
Nanjing
As the center of the empire, early-Ming Nanjing had worldwide connections. It was home of the admiral Zheng He, who went to sail the Pacific and Indian Oceans,
and it was visited by foreign dignitaries, such as a king from Borneo (Boni 渤泥), who died during his visit to China in 1408. The Tomb of the King of Boni, with
a spirit way and a tortoise stele, was discovered in Yuhuatai District (south of the walled city) in 1958, and has been restored.
</item 17>

<item 18>
Sino-Tibetan relations during the Ming dynasty
As evident in his imperial edicts, the Hongwu Emperor was well aware of the Buddhist link between Tibet and China and wanted to foster it. Rolpe Dorje, 4th
Karmapa Lama (1340–1383) rejected the Hongwu Emperor's invitation, although he did send some disciples as envoys to the court in Nanjing. The Hongwu Emperor
also entrusted his guru Zongluo, one of many Buddhist monks at court, to head a religious mission into Tibet in 1378–1382 in order to obtain Buddhist texts.
</item 18>

<item 19>
Sino-Tibetan relations during the Ming dynasty
The Information Office of the State Council of the PRC preserves an edict of the Zhengtong Emperor (r. 1435–1449) addressed to the Karmapa in 1445, written
after the latter's agent had brought holy relics to the Ming court. Zhengtong had the following message delivered to the Great Treasure Prince of Dharma, the
Karmapa:
</item 19>

<item 20>
Sino-Tibetan relations during the Ming dynasty
In his usurpation of the throne from the Jianwen Emperor (r. 1398–1402), the Yongle Emperor was aided by the Buddhist monk Yao Guangxiao, and like his father,
the Hongwu Emperor, the Yongle Emperor was "well-disposed towards Buddhism", claims Rossabi. On March 10, 1403, the Yongle Emperor invited Deshin Shekpa, 5th
Karmapa Lama (1384–1415), to his court, even though the fourth Karmapa had rejected the invitation of the Hongwu Emperor. A Tibetan translation in the 16th
century preserves the letter of the Yongle Emperor, which the Association for Asian Studies notes is polite and complimentary towards the Karmapa. The letter of
invitation reads,
</item 20>
=== END ITEM id=410b9d1db101eda5 ===

=== ITEM id=269cfed01ff4b607 ===
Gold sentences and facts:
Sentence 0: Denny Januar Ali, known as Denny JA (born 4 January 1963 in Palembang, South Sumatra) is an intellectual entrepreneur and best-selling author. He holds records in the academic, political, social media, literature and cultural worlds in Indonesia.
  Fact 0.0: Denny Januar Ali is known as Denny JA.
  Fact 0.1: Denny JA was born on 4 January 1963.
  Fact 0.2: Denny JA was born in Palembang, South Sumatra.
  Fact 0.3: Denny JA is an intellectual entrepreneur.
  Fact 0.4: Denny JA is a best-selling author.
Sentence 1: The Battle of Palembang was a battle of the Pacific theatre of World War II. It occurred near Palembang, on Sumatra, on 13–15 February 1942. The Royal Dutch Shell oil refineries at nearby Pladju (or Pladjoe) were the major objectives for the Empire of Japan in the Pacific War, because of an oil embargo imposed on Japan by the United States, the Netherlands, and the United Kingdom. With the area's abundant fuel supply and airfield, Palembang offered significant potential as a military base to both the Allies and the Japanese.
  Fact 1.0: Denny JA holds records in the academic world in Indonesia.
  Fact 1.1: Denny JA holds records in the political world in Indonesia.
  Fact 1.2: Denny JA holds records in the social media world in Indonesia.
  Fact 1.3: Denny JA holds records in the literature world in Indonesia.
  Fact 1.4: Denny JA holds records in the cultural world in Indonesia.

Retrieved items:
<item 1>
Battle of Long Island
The Battle of Long Island is also known as the Battle of Brooklyn and the Battle of Brooklyn Heights. It was fought on August 27, 1776 and was the first major
battle of the American Revolutionary War to take place after the United States declared its independence on July 4, 1776. It was a victory for the British Army
and the beginning of a successful campaign that gave them control of the strategically important city of New York. In terms of troop deployment and fighting, it
was the largest battle of the entire war.
</item 1>

<item 2>
American Revolutionary War
Date April 19, 1775 -- September 3, 1783 (8 years, 4 months and 15 days) Ratification effective: May 12, 1784 (9 years and 23 days) Location Eastern North
America, Caribbean Sea, Indian subcontinent, Africa, the Atlantic Ocean, and the Indian Ocean Result Allied victory: Peace of Paris British recognition of
American independence End of the First British Empire British retention of Canada and Gibraltar Territorial changes Great Britain cedes to the United States the
area east of the Mississippi River and south of the Great Lakes and St. Lawrence River Great Britain cedes East Florida, West Florida, and Menorca to Spain
Great Britain cedes Tobago and Senegal to France Dutch Republic cedes Negapatnam to Great Britain
</item 2>

<item 3>
Punjab, Pakistan
Maharaja Ranjit Singh's death in the summer of 1839 brought political chaos and the subsequent battles of succession and the bloody infighting between the
factions at court weakened the state. Relationships with neighbouring British territories then broke down, starting the First Anglo-Sikh War; this led to a
British official being resident in Lahore and the annexation in 1849 of territory south of the Satluj to British India. After the Second Anglo-Sikh War in 1849,
the Sikh Empire became the last territory to be merged into British India. In Jhelum 35 British soldiers of HM XXIV regiment were killed by the local resistance
during the Indian Rebellion of 1857.[citation needed]
</item 3>

<item 4>
Battle of the Monongahela
The Battle of the Monongahela (also known as the Battle of Braddock's Field and the Battle of the Wilderness) took place on 9 July 1755, at the beginning of the
French and Indian War, at Braddock's Field in what is now Braddock, Pennsylvania, east of Pittsburgh. A British force under General Edward Braddock, moving to
take Fort Duquesne, was defeated by a force of French and Canadian troops under Captain Daniel Liénard de Beaujeu with its American Indian allies.
</item 4>

<item 5>
Umayyad Caliphate
Following this battle, Ali fought a battle against Muawiyah, known as the Battle of Siffin. The battle was stopped before either side had achieved victory, and
the two parties agreed to arbitrate their dispute. After the battle Amr ibn al-As was appointed by Muawiyah as an arbitrator, and Ali appointed Abu Musa
Ashaari. Seven months later, in February 658, the two arbitrators met at Adhruh, about 10 miles north west of Maan in Jordon. Amr ibn al-As convinced Abu Musa
Ashaari that both Ali and Muawiyah should step down and a new Caliph be elected. Ali and his supporters were stunned by the decision which had lowered the
Caliph to the status of the rebellious Muawiyah I. Ali was therefore outwitted by Muawiyah and Amr. Ali refused to accept the verdict and found himself
technically in breach of his pledge to abide by the arbitration. This put Ali in a weak position even amongst his own supporters.
</item 5>

<item 6>
Nawabs of Bengal and Murshidabad
The break - up of the centralised Mughal empire by 1750, led to the creation of numerous semi-independent kingdoms (all provinces of the former Mughal empire).
Nawab Siraj ud - Daulah was defeated by the British forces of Sir Robert Clive in the Battle of Plassey in 1757. Thereafter the Nawab of Bengal became a
``puppet ruler ''depending on military support from British East India company to secure their throne. Siraj - ud - Daulah was replaced by Mir Jaffer. He was
personally led to the throne by Robert Clive, after triumph of the British in the battle. He briefly tried to re-assert his power by allying with the Dutch, but
this plan was ended by the Battle of Chinsurah.
</item 6>

<item 7>
Umayyad Caliphate
Ali was assassinated in 661 by a Kharijite partisan. Six months later in the same year, in the interest of peace, Hasan ibn Ali, highly regarded for his wisdom
and as a peacemaker, and the Second Imam for the Shias, and the grandson of Muhammad, made a peace treaty with Muawiyah I. In the Hasan-Muawiya treaty, Hasan
ibn Ali handed over power to Muawiya on the condition that he be just to the people and keep them safe and secure, and after his death he not establish a
dynasty. This brought to an end the era of the Rightly Guided Caliphs for the Sunnis, and Hasan ibn Ali was also the last Imam for the Shias to be a Caliph.
Following this, Mu'awiyah broke the conditions of the agreement and began the Umayyad dynasty, with its capital in Damascus.
</item 7>

<item 8>
Umayyad Caliphate
This put Ali in a weak position even amongst his own supporters. The most vociferous opponents in Ali's camp were the very same people who had forced Ali into
the ceasefire. They broke away from Ali's force, rallying under the slogan, "arbitration belongs to God alone." This group came to be known as the Kharijites
("those who leave"). In 659 Ali's forces and the Kharijites met in the Battle of Nahrawan. Although Ali won the battle, the constant conflict had begun to
affect his standing, and in the following years some Syrians seem to have acclaimed Muawiyah as a rival caliph.
</item 8>

<item 9>
Battle of Badr
Battle of Badr Part of the Muslim - Quraish Wars Scene from Siyer - i Nebi, Hamza and Ali leading the Muslim armies at Badr. The writing is Ottoman Naskh. Date
13 March 624 CE / 17 Ramadan, 2 AH Location At the wells of Badr, 70 mi (110 km) southwest of Medina Result Decisive Muslim victory Belligerents Muslims of
Medina Quraish of Mecca Commanders and leaders Muhammad Hamza ibn Abd al - Muttalib Ali ibn Abi Talib Abu - Bakr Umar ibn Al - Khattab Abu Jahl ⱶ Utba ibn
Rabi'ah ⱶ Umayyah ibn Khalaf ⱶ Hind al - Hunnud Strength 313 infantry and cavalry: 2 horses and 70 camels 950 infantry and cavalry: 100 horses and 170 camels
Casualties and losses 14 killed 70 killed, 70 prisoners
</item 9>

<item 10>
Adhai Din Ka Jhonpra
The original building was partially destroyed and converted into a mosque by Qutb - ud - Din - Aibak of Delhi in the late 12th century. According to a local
legend, after defeating Vigraharaja's nephew Prithviraja III in the Second Battle of Tarain, Muhammad Ghori passed through Ajmer. There, he saw the magnificent
temples, and ordered his slave general Qutb - ud - Din - Aibak to destroy them, and construct a mosque -- all within 60 hours (that is, ​ 2 ⁄ days). The
artisans could not build a complete mosque in 60 hours time, but constructed a brick screen wall where Ghori could offer prayers. By the end of the century, a
complete mosque was built.
</item 10>

<item 11>
Battle of Balanjar (650s)
The Battle of Balanjar was a battle that took place during the First Khazar-Arab War between the armies of the Khazar Khaganate and the Caliphate, whose
commanding general was Abd ar-Rahman ibn Rabiah.
</item 11>

<item 12>
Ali
Ali was born inside the sacred sanctuary of the Kaaba in Mecca, the holiest place in Islam, to Abu Talib and Fatimah bint Asad. He was the first male who
accepted Islam, and, according to some authors, the first Muslim. Ali protected Muhammad from an early age and took part in almost all the battles fought by the
nascent Muslim community. After migrating to Medina, he married Muhammad's daughter Fatimah. He was appointed caliph by Muhammad's companions in 656, after
Caliph Uthman ibn Affan was assassinated. Ali's reign saw civil wars and in 661, he was attacked and assassinated by a Kharijite while praying in the Great
Mosque of Kufa, being martyred two days later.Ali is important to both Shias and Sunnis, politically and spiritually. The numerous biographical sources about
Ali are often biased according to sectarian lines, but they agree that he was a pious Muslim, devoted to the cause of Islam and a just ruler in accordance with
the Qur'an and the Sunnah.
</item 12>

<item 13>
Battle of Zenta
The Battle of Zenta or Battle of Senta, fought on 11 September 1697 just south of Zenta (Serbian: Senta; then part of the Ottoman Empire; today in Serbia), on
the east side of the Tisa river, was a major engagement in the Great Turkish War (1683–1699) and one of the most decisive defeats in Ottoman history. In a
surprise attack, Habsburg Imperial forces routed the Ottoman army which was crossing the river. At the cost of a few hundred losses, the Habsburg forces
inflicted thousands of casualties on the Ottomans, dispersed the remainder and captured the Ottoman treasure. As an immediate consequence, the Ottoman Empire
lost control over Banat, while in the long run, the Habsburg victory at Zenta was the last decisive step that forced the Ottoman Empire into the Treaty of
Karlowitz (1699), ending the Ottoman control of large parts of Central Europe.
</item 13>

<item 14>
History of India
After this victory, Nader captured and sacked Delhi, carrying away many treasures, including the Peacock Throne. The Mughal dynasty was reduced to puppet rulers
by 1757. The remnants of the Mughal dynasty were finally defeated during the Indian Rebellion of 1857, also called the 1857 War of Independence, and the remains
of the empire were formally taken over by the British while the Government of India Act 1858 let the British Crown assume direct control of India in the form of
the new British Raj.
</item 14>

<item 15>
Umayyad Caliphate
Conflicts over Uthman's policies led to his murder in 656. Ali, the cousin and son - in - law of Muhammad, became caliph and moved his capital from Medina to
Kufa. He soon met with resistance from several factions, especially from Muawiyah, the governor of Syria, who wanted Uthman's murderers arrested. Muhammad's
wife, Aisha, and two companions of Muhammad, Talhah and Al - Zubayr, supported this demand. The conflict resulted in the First Fitna (``civil war '') from 656
until 661. Ali was victorious against Aisha in the Battle of the Camel in 656 but the Battle of Siffin (July 657) against Muawiyah was inconclusive. Ali's
position als Caliph was weakened when he first agreed to an arbitration but then refused to accept the verdict, that both Ali and Muawiyah should step down and
a new Caliph be chosen. In 661, the most vociferous opponents of the arbitration, the Kharijites, tried to kill both rivals; while Ali was killed, the attempt
on Muawiyah failed.
</item 15>

<item 16>
History of India
The empire went into decline thereafter. The Mughals suffered several blows due to invasions from Marathas and Afghans. During the decline of the Mughal Empire,
several smaller states rose to fill the power vacuum and themselves were contributing factors to the decline. In 1737, the Maratha general Bajirao of the
Maratha Empire invaded and plundered Delhi. Under the general Amir Khan Umrao Al Udat, the Mughal Emperor sent 8,000 troops to drive away the 5,000 Maratha
cavalry soldiers. Baji Rao, however, easily routed the novice Mughal general and the rest of the imperial Mughal army fled. In 1737, in the final defeat of
Mughal Empire, the commander-in-chief of the Mughal Army, Nizam-ul-mulk, was routed at Bhopal by the Maratha army. This essentially brought an end to the Mughal
Empire. In 1739, Nader Shah, emperor of Iran, defeated the Mughal army at the Battle of Karnal.
</item 16>

<item 17>
Bahadur Shah Zafar
Mirza Abu Zafar Sirajuddin Muhammad Bahadur Shah Zafar (24 October 1775 -- 7 November 1862) was the last Mughal emperor. He was the second son of Akbar ll of
and became the successor to his father, Akbar II, upon his death on 28 September 1837. He was a nominal Emperor, as the Mughal Empire existed in name only and
his authority was limited only to the city of Delhi (Shahjahanabad). Following his involvement in the Indian Rebellion of 1857, the British exiled him to
Rangoon in British - controlled Burma, after convicting him on conspiracy charges.
</item 17>

<item 18>
Indian Rebellion of 1857
After the outbreak of the mutiny in Meerut, the rebels very quickly reached Delhi and declared its 81 - year - old Mughal ruler, Bahadur Shah Zafar, as Emperor
of Hindustan. Soon, they also captured large tracts of the North - Western Provinces and Awadh (Oudh). The East India Company's response came rapidly as well.
With help from reinforcements, Kanpur was retaken by mid-July 1857 and Delhi by the end of September. Even so, it then took the remainder of 1857 and the better
part of 1858 for the rebellion to be suppressed in Jhansi, Lucknow, and especially the Awadh countryside. Other regions of Company - controlled India -- the
Bengal Presidency, the Bombay Presidency and the Madras Presidency -- remained largely calm. In the Punjab, the Sikhs crucially helped the British by providing
both soldiers and support.
</item 18>

<item 19>
Denny Januar Ali
Denny Januar Ali, known as Denny JA (born 4 January 1963 in Palembang, South Sumatra) is an intellectual entrepreneur and best-selling author. He holds records
in the academic, political, social media, literature and cultural worlds in Indonesia.
</item 19>

<item 20>
Battle of Leuven (1831)
The Battle of Leuven was a battle of the Ten Days' Campaign during the Belgian Revolution. The battle took place on 12 August and officially ended on 13 August
1831. The Dutch army defeated the Belgian rebels, but were forced to withdraw in order to avoid war with France, as a large French army under Maréchal Gérard
had crossed the border to support the Belgian rebels. They concluded a truce with the Belgians, allowing them to take the city for a few hours on 13 August.
</item 20>
=== END ITEM id=269cfed01ff4b607 ===

=== ITEM id=2964492c4178eead ===
Gold sentences and facts:
Sentence 0: The Bourne Ultimatum is a 2007 action spy film directed by Paul Greengrass loosely based on the novel of the same name by Robert Ludlum.  The screenplay was written by Tony Gilroy, Scott Z. Burns and George Nolfi and based on a screen story of the novel by Gilroy.  The Bourne Ultimatum is the third in the Jason Bourne film series, being preceded by The Bourne Identity (2002) and The Bourne Supremacy (2004). The fourth film, The Bourne Legacy, was released in August 2012, without the involvement of Damon, and the fifth film (a direct sequel to Ultimatum), Jason Bourne, was released in July 2016.
  Fact 0.0: The Bourne Ultimatum is a 2007 action spy film directed by Paul Greengrass.
  Fact 0.1: The Bourne Ultimatum is loosely based on the novel of the same name by Robert Ludlum.
  Fact 0.2: The screenplay of The Bourne Ultimatum was written by Tony Gilroy, Scott Z. Burns and George Nolfi.
  Fact 0.3: The screenplay of The Bourne Ultimatum was based on a screen story of the novel by Gilroy.
  Fact 0.4: The Bourne Ultimatum is the third film in the Jason Bourne film series.
  Fact 0.5: The Bourne Ultimatum is preceded by The Bourne Identity (2002).
  Fact 0.6: The Bourne Ultimatum is preceded by The Bourne Supremacy (2004).
  Fact 0.7: The fourth film, The Bourne Legacy, was released in August 2012 without the involvement of Damon.
  Fact 0.8: The fifth film, Jason Bourne, is a direct sequel to Ultimatum.
  Fact 0.9: Jason Bourne was released in July 2016.
Sentence 1: The Bourne Ultimatum is the third Jason Bourne novel written by Robert Ludlum and a sequel to "The Bourne Supremacy" (1986). First published in 1990, it was the last Bourne novel to be written by Ludlum himself. Eric Van Lustbader wrote a sequel titled "The Bourne Legacy" fourteen years later.
  Fact 1.0: The Bourne Ultimatum is the third Jason Bourne novel written by Robert Ludlum.
  Fact 1.1: The Bourne Ultimatum is a sequel to "The Bourne Supremacy" (1986).
  Fact 1.2: The Bourne Ultimatum was first published in 1990.
  Fact 1.3: The Bourne Ultimatum was the last Bourne novel to be written by Ludlum himself.
  Fact 1.4: Eric Van Lustbader wrote a sequel titled "The Bourne Legacy" fourteen years later.

Retrieved items:
<item 1>
Malta Story
Malta Story is a 1953 British war film, directed by Brian Desmond Hurst, which is based on the heroic air defence of Malta during the Siege of Malta in the
Second World War. The film uses real and unique footage of the locations at which the battles were fought and includes a love story between a RAF pilot and a
Maltese woman, as well as the anticipated execution of her brother, caught as an Italian spy. The character of "Peter Ross" is loosely based on Adrian
Warburton.
</item 1>

<item 2>
Once Upon a Time in Venice
Bruce Willis as Steve Ford, a Los Angeles private detective whose dog is stolen by a gang. Jason Momoa as Spyder, a drug lord who forces Steve to do some jobs
for the safety of his dog. John Goodman as Dave Phillips, Steve's best friend. Thomas Middleditch as John, an assistant in his operation to Steve. Famke Janssen
as Katey Ford, Steve's sister - in - law. Adam Goldberg as Lou the Jew, a real estate developer Elisabeth Röhm as Anne Phillips, Dave's ex Stephanie Sigman as
Lupe, Spyder's girlfriend. Wood Harris as Prince Christopher McDonald as Mr. Carter Adrian Martinez as Tino, the owner of a local pizza store who wants to help
Steve. Kal Penn as Rajeesh, a grocery store clerk. Ken Davitian as Yuri Victor Ortiz as Chewy Emily Robinson as Taylor Ralph Garman as Bum Ron Funches as Mocha
Jessica Gomes as Nola
</item 2>

<item 3>
The Bourne Supremacy
The Bourne Supremacy is the second Jason Bourne novel written by Robert Ludlum, first published in 1986. It is the sequel to Ludlum's bestseller "The Bourne
Identity" (1980) and precedes Ludlum's final Bourne novel, "The Bourne Ultimatum" (1990).
</item 3>

<item 4>
Proud Mary (film)
Mary is a successful hitwoman working for an organized crime family in Boston. However, her life is completely shifted when she meets a young boy whose path she
crosses when a professional hit goes wrong and she leaves the boy orphaned.
</item 4>

<item 5>
The Beach (film)
The Beach is a 2000 English - language drama film directed by Danny Boyle and based on the 1996 novel of the same name by Alex Garland, which was adapted for
the film by John Hodge. The film stars Leonardo DiCaprio, Tilda Swinton, Virginie Ledoyen, Guillaume Canet, and Robert Carlyle. It was filmed on the Thai island
Koh Phi Phi.
</item 5>

<item 6>
Lost (TV series)
For example, scenes set in a Sydney Airport were filmed at the Hawaii Convention Center, while a World War II-era bunker was used as both an Iraqi Republican
Guard installation and a Dharma Initiative research station. Scenes set in Germany during the winter were filmed at the Bernice P. Bishop Museum, with crushed
ice scattered everywhere to create snow and Russian storeshop and automobile signs on the street. Several scenes in the Season 3 finale, "Through the Looking
Glass", were shot in Los Angeles, including a hospital set borrowed from Grey's Anatomy. Two scenes during season four were filmed in London because Alan Dale,
who portrays Widmore, was at the time performing in the musical Spamalot and was unable to travel to Hawaii. Extensive archives of filming locations are tracked
at a repository at the Lost Virtual Tour.
</item 6>

<item 7>
The Faithful Spy
The Faithful Spy is a novel by "New York Times" reporter Alex Berenson. The novel won an Edgar award for Best First novel. It was published in 2006 by Random
House and deals with the September 11th terrorist attacks.
</item 7>

<item 8>
Deepwater Horizon (film)
On August 19, 2014, casting began, with actor Mark Wahlberg added in the lead role of the film. Wahlberg plays Mike Williams, a real - life electronics
technician on the Deepwater Horizon oil rig. On March 18, 2015, Gina Rodriguez was set to play a woman named Andrea Fleytas, who was on the bridge on board the
Deepwater Horizon at the time of the blowout, and frantically tried to contact the Coast Guard. On April 10, 2015, Deadline reported that Dylan O'Brien was in
talks to play Caleb Holloway. Kurt Russell joined the film on the same day O'Brien was in talks. Soon after, John Malkovich was confirmed cast, as a BP
representative who fatally underestimates the dangers of working on the rig. Kate Hudson was announced as a cast member in May, 2015, and playing the wife of
Wahlberg's character; her role will be her first on - screen pairing with Russell, her stepfather, although they shared no dialogue in the film.
</item 8>

<item 9>
Moonraker (film)
At the Rio de Janeiro location, many months later, Roger Moore arrived several days later than scheduled for shooting due to recurrent health problems and an
attack of kidney stones that he had suffered while in France. After arriving in Rio de Janeiro, Moore was immediately whisked off the plane and went straight to
hair and make - up work, before reboarding the plane, to film the sequence with him arriving as James Bond in the film. Sugarloaf Mountain was a prominent
location in the film, and during filming of the cable car sequence in which Bond and Goodhead are attacked by Jaws during mid-air transportation high above Rio
de Janeiro, the stuntman Richard Graydon slipped and narrowly avoided falling to his death. For the scene in which Jaws bites into the steel tramway cable with
his teeth, the cable was actually made of liquorice, although Richard Kiel was still required to use his steel dentures.
</item 9>

<item 10>
The Bodyguard (1992 film)
Frank, Rachel, Rachel's driver Henry (Christopher Birt), Rachel's son Fletcher (DeVaughn Nixon), and her sister Nicki (Michele Lamar Richards) then travel to a
large lakefront cabin in the mountains, the home of Frank's father, Herb (Ralph Waite). The next day, Fletcher is almost killed when a bomb explodes inside the
boat he rode moments before. After finding footprints around the cabin and sabotaged automobiles, Frank realizes that Rachel's stalker has followed them. After
securing the house for the night, Frank learns that Rachel's obsessive stalker and the person trying to kill her are not the same person. Angry and drunk, Nicki
admits that during a drug - induced fit of jealousy she hired a hitman to kill Rachel, but that the letters from the stalker came before that. However, she can
not call it off because she does not know the killer's identity.
</item 10>

<item 11>
Undercovers (TV series)
Undercovers is an American action spy television series created by J. J. Abrams and Josh Reims that aired NBC from September 22 to December 29, 2010. They were
executive producers of the pilot along with Abrams' frequent collaborator Bryan Burk.
</item 11>

<item 12>
Bourne (film series)
Producer Frank Marshall said Universal Pictures is hoping to plan a sequel to Jason Bourne, making it the sixth Bourne film. He also stated that a sequel to The
Bourne Legacy featuring Renner's Cross is unlikely although he did not explicitly rule it out. However, in March 2017, Matt Damon cast doubt upon a sequel,
hinting that people ``might be done ''with the character.
</item 12>

<item 13>
The Official Story
The film deals with the story of an upper middle class couple who lives in Buenos Aires with an illegally adopted child. The mother comes to realize that her
daughter may be the child of a desaparecido, a victim of the forced disappearances that occurred during Argentina's last military dictatorship (1976 - 1983),
which was marred by widespread human rights violations and a genocide.
</item 13>

<item 14>
Assassin's Creed IV: Black Flag
As is the case in previous games in the Assassin's Creed series, the story is divided into two intertwined halves, with one in the present day, one in a
historical setting, and the events of each influencing the other. Although the present - day story had previously established that an Animus was required to
view one's ancestors memories, the ending of Assassin's Creed III reveals that Abstergo can now view a host's genetic memories simply by sequencing the host's
DNA. As such, the player character is hired by Abstergo Entertainment to investigate a pivotal character in Desmond's ancestry, the Assassin Edward Kenway. A
notorious pirate and privateer operating during the Golden Age of Piracy, Kenway's story is set in the Caribbean, and mixes open - ended ship - based
exploration with combat and land - based adventures in Cuba and Jamaica, and on a number of Caribbean islands, parts of southern Florida and eastern Mexico.
</item 14>

<item 15>
The Spy Who Dumped Me
The Spy Who Dumped Me is a 2018 American action comedy film directed by Susanna Fogel and co-written by Fogel and David Iserson. The film stars Mila Kunis, Kate
McKinnon, Justin Theroux, Sam Heughan, Hasan Minhaj and Gillian Anderson and follows two best friends who are chased through Europe by assassins after one of
their ex-boyfriends turns out to be a CIA agent. The film was released in the United States on August 3, 2018, by Lionsgate. It has grossed over $72 million and
received mixed reviews from critics, who questioned the film's intended genre and tone but praised the performances.
</item 15>

<item 16>
John Connor
In The Terminator, John is mentioned and is the basis of the film. The Terminator (Arnold Schwarzenegger) is attempting to kill Sarah Connor (Linda Hamilton)
because she will be his mother, but does not make a physical appearance. However, at the end of the film, Sarah is shown to be pregnant with John.
</item 16>

<item 17>
Adewale Akinnuoye-Agbaje
Adewale Akinnuoye - Agbaje (/ ˌædeɪˈwɑːleɪ ˌækɪˈnuː. eɪ ɑː ɡˈbɑːdʒeɪ /; born 22 August 1967) is an English actor and former fashion model. He is best known for
his roles as Lock - Nah in The Mummy Returns, Nykwana Wombosi in The Bourne Identity, Mr. Eko on Lost, and Simon Adebisi on Oz. His more recent roles include
Malko in the fifth season of the HBO series Game of Thrones, providing the voice to the title character on the animated series Major Lazer, Dave Duerson in the
NFL biopic drama Concussion, and Killer Croc in Suicide Squad.
</item 17>

<item 18>
The Bourne Deception
The Bourne Deception is the title for the novel by Eric Van Lustbader and the seventh novel in the Jason Bourne series created by Robert Ludlum. It was released
on June 9, 2009. It is Lustbader's fourth Bourne novel, following "The Bourne Sanction," which was published in 2008.
</item 18>

<item 19>
John "Hannibal" Smith
Colonel John ``Hannibal ''Smith, played by George Peppard, is a fictional character and one of the four protagonists of the 1980s action - adventure television
series The A-Team. The producers originally had James Coburn in mind to play the part of Hannibal, but it eventually ended up going to Peppard.
</item 19>

<item 20>
Bourne (film series)
Film U.S. release date Director Screenwriter (s) Story by Producer (s) The Bourne Identity June 14, 2002 (2002 - 06 - 14) Doug Liman Tony Gilroy and William
Blake Herron Doug Liman, Patrick Crowley and Richard N. Gladstein The Bourne Supremacy July 23, 2004 (2004 - 07 - 23) Paul Greengrass Tony Gilroy Frank
Marshall, Patrick Crowley and Paul L. Sandberg The Bourne Ultimatum August 3, 2007 (2007 - 08 - 03) Tony Gilroy, Scott Z. Burns and George Nolfi Tony Gilroy The
Bourne Legacy August 10, 2012 (2012 - 08 - 10) Tony Gilroy Tony Gilroy and Dan Gilroy Frank Marshall, Patrick Crowley, Jeffrey M. Weiner and Ben Smith Jason
Bourne July 29, 2016 (2016 - 07 - 29) Paul Greengrass Paul Greengrass and Christopher Rouse Matt Damon, Paul Greengrass, Gregory Goodman, Frank Marshall,
Jeffrey M. Weiner and Ben Smith
</item 20>

<item 21>
The Man from U.N.C.L.E.
Originally, co-creator Sam Rolfe wanted to leave the meaning of U.N.C.L.E. ambiguous so it could refer to either ``Uncle Sam ''or the United Nations. Concerns
by Metro - Goldwyn - Mayer's (MGM) legal department about using`` U.N.'' for commercial purposes resulted in the producers' clarification that U.N.C.L.E. was an
acronym for the United Network Command for Law and Enforcement. Each episode had an ``acknowledgement ''to the U.N.C.L.E. in the end titles.
</item 21>

<item 22>
24: Legacy
Consisting of 12 episodes, the show follows the life of war hero Eric Carter (Corey Hawkins) using real time method of narration. Miranda Otto plays Rebecca
Ingram, the former head of the now revived Counter Terrorist Unit in Washington, D.C. Set three years after the events of 24: Live Another Day, it adheres to
the real time concept of covering the events of a 24 - hour period and begins and ends at 12: 00 p.m. However, like Live Another Day, there is a 12 - hour time
jump within the final episode.
</item 22>

<item 23>
List of The Blacklist characters
Brian Dennehy as Dominic Wilkinson, Katarina's father and Liz's birth grandfather who blamed Reddington. He tasked Dom in hiding a box containing a key for an
island off the coast of Brunei. Red explained he was trying to avoid coming back to Dom after the first time because of both the war with Kaplan and his need to
protect Dom. He tells Dom that if he does n't return alive and Kaplan kills him, Red asks Dom to find Liz and tell the truth about him being her grandfather. In
``The Invisible Hand '', after Liz questions him about his involvement as a Soviet spy, he calls Red to inform him that she is getting closer to the truth and
that he needs to tell her soon.
</item 23>

<item 24>
Proof of Life
The Republic of Tecala, where most of Proof of Life is set, is a fictional South American country. Tecala has long been the scene of an internal conflict
between its government forces and the Liberation Army of Tecala (ELT). The ELT was originally a Marxist guerrilla group supported by the Soviet Union, but after
the Soviet Union's dissolution in 1991, the ELT's primary source of funding fell through, and they began kidnapping people for ransom to fund their operations.
A map seen in the film is that of Ecuador. The country's capital Quito was chosen along with the eastern jungle and the nearby city of Baños de Agua Santa in
the Ecuadorian Andes.
</item 24>

<item 25>
The Bourne Sanction
The Bourne Sanction is the title for the novel by Eric Van Lustbader and the sixth novel in the Jason Bourne series created by Robert Ludlum. It was released on
July 29, 2008. It is Lustbader's third Bourne novel, following "The Bourne Betrayal" that was published in 2007.
</item 25>

<item 26>
Miles Straume
Miles Straume is a fictional character played by Ken Leung on the ABC television series "Lost". Miles is introduced early in the fourth season as a hotheaded
and sarcastic medium as a crew member aboard the freighter called the "Kahana" that is offshore the island where most of "Lost" takes place. Miles arrives on
the island and is eventually taken captive by John Locke (played by Terry O'Quinn), who suspects that those on the freighter are there to harm his fellow crash
survivors of Oceanic Airlines Flight 815 and expose the island to the general public. Miles is on a mission to obtain Ben Linus (Michael Emerson); instead, he
tries to cut a deal with Ben to lie to Miles's employer Charles Widmore (Alan Dale) that Ben is dead.
</item 26>

<item 27>
Susan Banks
Kristen's attempt to force Susan into giving the child back ends with the death of Susan's identical sister, Penelope Kent. Fearing she'll be charged with
murder, Kristen pretends to be Susan and is forced to marry Susan's boyfriend, Edmund Crumb (Adam Caine). In the meantime, ``Susan ''and Edmund go on a
honeymoon and Laura is arrested for Kristen's murder. Edmund admits to Kristen's`` murder'' and they soon run into the real Susan who explains that Kristen sold
her into a harem; it is then revealed that the dead person was Susan's other sibling, Penelope Kent. To get revenge against Kristen, Susan exchanges her freedom
for Kristen to be sold to the harem.
</item 27>

<item 28>
Gone Baby Gone
Casey Affleck -- Patrick Kenzie Michelle Monaghan -- Angie Gennaro Morgan Freeman -- Captain Jack Doyle Ed Harris -- Detective Sergeant Remy Bressant John
Ashton -- Detective Nick Poole Amy Ryan -- Helene McCready Madeline O'Brien -- Amanda McCready Amy Madigan -- Beatrice ``Bea ''McCready Titus Welliver -- Lionel
McCready Slaine -- Bubba Rogowski Edi Gathegi -- Cheese Mark Margolis -- Leon Trett Michael K. Williams -- Devin Jill Quigg -- Dottie
</item 28>

<item 29>
The Wolverine (film)
Meanwhile, Yukio arrives and kills Dr. Green. As Logan fights the Silver Samurai. The Silver Samurai severs Logan's adamantium claws and begins to extract
Logan's healing abilities through his bone marrow, revealing himself to be Ichirō, who had faked his death. Ichirō regains his youth, but Mariko intervenes and
stabs Ichirō with Logan's severed claws. Logan regenerates his bone claws and kills Ichirō. Logan collapses and has one final hallucination of Jean, in which he
decides to finally let her go. Mariko becomes CEO of Yashida Industries and bids farewell to Logan as he prepares to leave Japan. Yukio vows to stay by Logan's
side as his bodyguard, and they depart to places unknown.
</item 29>

<item 30>
Alien (franchise)
Several novelizations of each of the six films and some comic books as well as original canonical novels based on the franchise have been released. The original
novels include Alien: Out of the Shadows, Alien: Sea of Sorrows, Alien: River of Pain, marketed as the Canonical Alien Trilogy and the short story collection
Aliens: Bug Hunt. Out of the Shadows and River of Pain were adapted into audio dramas in 2016 & 2017 respectively released on the Alien Day of the respective
year. Alan Dean Foster published Alien: Covenant -- Origins, a novel set between the events of Prometheus and Alien: Covenant
</item 30>

<item 31>
The Shelbourne Ultimatum
The Shelbourne Ultimatum is a 2012 novel by Irish journalist and author Paul Howard and the twelfth in the Ross O'Carroll-Kelly series.
</item 31>

<item 32>
The 6th Day
The 6th Day is a 2000 American science fiction action film directed by Roger Spottiswoode and starring Arnold Schwarzenegger, Tony Goldwyn, Michael Rapaport and
Robert Duvall. In the film, a family man of the future is illegally cloned by accident as part of a vast conspiracy involving a shady billionaire businessman,
and is thrust into a struggle to clear his name and protect his family from the conspirators who seek to keep the cloning a secret. The title refers to the
Christian Genesis creation narrative, where God created mankind on the sixth day. The film was Terry Crews' acting debut.
</item 32>

<item 33>
A Prisoner of Birth
A Prisoner of Birth is a mystery novel by English author Jeffrey Archer, first published on 6 March 2008 by Macmillan. This book is a contemporary retelling of
Dumas's "The Count of Monte Cristo". The novel saw Archer return to the first place in the fiction best-seller list for the first time in a decade.
</item 33>

<item 34>
The Bourne Ultimatum (film)
The Bourne Ultimatum is a 2007 action spy film directed by Paul Greengrass loosely based on the novel of the same name by Robert Ludlum.  The screenplay was
written by Tony Gilroy, Scott Z. Burns and George Nolfi and based on a screen story of the novel by Gilroy.  The Bourne Ultimatum is the third in the Jason
Bourne film series, being preceded by The Bourne Identity (2002) and The Bourne Supremacy (2004). The fourth film, The Bourne Legacy, was released in August
2012, without the involvement of Damon, and the fifth film (a direct sequel to Ultimatum), Jason Bourne, was released in July 2016.
</item 34>

<item 35>
The Bourne Betrayal
The Bourne Betrayal is the title for the novel by Eric Van Lustbader and the fifth novel in the Jason Bourne series created by Robert Ludlum. It was published
in June 2007. It is Lustbader's second Bourne novel, following "The Bourne Legacy" that was published in 2004. Lustbader has written a sequel to "The Bourne
Betrayal" titled "The Bourne Sanction".
</item 35>

<item 36>
The Book of Bond
The Book of Bond or, Every Man His Own 007 is a book by Kingsley Amis which was first published by Jonathan Cape in 1965. For this work, Amis used the pseudonym
Lt.-Col. William ("Bill") Tanner. In Ian Fleming's James Bond novels, Bill Tanner is M's chief of staff and a recurring character throughout the series.
</item 36>

<item 37>
Emma Peel
Emma Peel is a fictional spy played by Diana Rigg in the British 1960s adventure television series The Avengers, and by Uma Thurman in the 1998 film version.
She was born Emma Knight, the daughter of an industrialist, Sir John Knight.
</item 37>

<item 38>
The Bourne Legacy (film)
The titular character Jason Bourne does not appear in The Bourne Legacy, because actor Matt Damon chose not to return for the fourth film, due to Paul
Greengrass not directing. Bourne is shown in pictures and mentioned by name several times throughout the film. Tony Gilroy, co-screenwriter of the first three
films, sought to continue the story of the film series without changing its key events, and parts of The Bourne Legacy take place at the same time as the
previous film, The Bourne Ultimatum (2007).
</item 38>

<item 39>
French Connection II
French Connection II is a 1975 action thriller film starring Gene Hackman and directed by John Frankenheimer. It is a fictional sequel to the initially true
story of the 1971 Academy Award winning picture "The French Connection". The film expands on the central character of Det. Jimmy "Popeye" Doyle who travels to
Marseille, France where he is attempting to track down French drug-dealer Alain Charnier, who escaped at the end of the first film. Hackman won an Academy Award
for Best Actor for the original "The French Connection" and he and Fernando Rey are the only returning cast members.
</item 39>

<item 40>
Karl Urban
Karl - Heinz Urban (born 7 June 1972) is a New Zealand actor. He has played Julius Caesar and Cupid in Xena: Warrior Princess and Hercules: The Legendary
Journeys, Éomer in the second and third installments of Peter Jackson's The Lord of the Rings trilogy, Munder in Ghost Ship, Kirill in The Bourne Supremacy,
Black Hat in Priest, John Grimm in Doom, William Cooper in Red, Gavin in Pete's Dragon, Vincent in The Loft, Vaako in the second and third installments of the
Riddick film series, Dr. Leonard ``Bones ''McCoy in Star Trek, Star Trek Into Darkness and Star Trek Beyond, and Judge Dredd in Dredd. He won acclaim for his
performances in New Zealand films The Price of Milk and Out of the Blue. He also played the main character John Kennex in the short - lived television series
Almost Human. He plays Skurge in the 2017 Marvel Studios film Thor: Ragnarok.
</item 40>

<item 41>
Terminator (character)
Cyberdyne Systems Series T-800 / T-850 Model 101, or "The Terminator", is a fictional character from the "Terminator" franchise portrayed by both Arnold
Schwarzenegger and numerous actor stand-ins digitally overlaid with Schwarzenegger's likeness. The Terminator itself is part of a series of machines created by
Skynet for infiltration-based assassination missions, and while an android for its appearance resembling a human, it is described as a cybernetic organism
consisting of living tissue over a robotic endoskeleton.
</item 41>

<item 42>
Dominic Toretto
In The Fate of the Furious, Dom has betrayed his family and friends at the behest of a mysterious, seductive woman known as Cipher. After betraying his team to
steal an EMP device they were assigned to recover, it is revealed that Cipher -- the true mastermind behind both the attempted creation of the Nightshade device
in Fast & Furious 6 and also the near - theft of the God's Eye hacking device in Furious 7 -- has captured Elena and Dom's previously - unknown son, using them
as blackmail tools to ensure Dom's cooperation. Despite Cipher's dismissal of Dom's views on family and her access to multiple surveillance systems, Dom manages
to use his contacts to pass on a message to Magdalene Shaw, the mother of Deckard and Owen Shaw, allowing her to retrieve her sons and send them aboard Cipher's
plane via a tracking device slipped into Dom's necklace. Once the Shaws retrieve his son -- as Elena having been killed earlier for Cipher to make a point to
Dom -- Dom rejoins his team and destroys a Russian nuclear submarine Cipher was attempting to steal. Although Cipher escapes, Dom vows to protect his new son,
naming the boy Brian after his brother - in - law and best friend.
</item 42>

<item 43>
The Bourne Ultimatum
The Bourne Ultimatum is the third Jason Bourne novel written by Robert Ludlum and a sequel to "The Bourne Supremacy" (1986). First published in 1990, it was the
last Bourne novel to be written by Ludlum himself. Eric Van Lustbader wrote a sequel titled "The Bourne Legacy" fourteen years later.
</item 43>

<item 44>
The Bourne Legacy (film)
The Bourne Legacy is a 2012 American action thriller film directed by Tony Gilroy, and is the fourth installment in the series of films adapted from the Jason
Bourne novels originated by Robert Ludlum and continued by Eric Van Lustbader, being preceded by The Bourne Identity (2002), The Bourne Supremacy (2004), and
The Bourne Ultimatum (2007). Although this film has the same title as Van Lustbader's first Bourne novel, The Bourne Legacy, the actual screenplay bears little
resemblance to the novel. Unlike the novel, which features Jason Bourne as the principal character, the film centers on black ops agent Aaron Cross (played by
Jeremy Renner), an original character. In addition to Renner, the film stars Rachel Weisz and Edward Norton.
</item 44>

<item 45>
The Fate of the Furious
Tego Calderón and Don Omar reprise their roles from previous films as Tego Leo and Rico Santos, former members of Dom's team from the Dominican Republic and Rio
de Janeiro, respectively. Luke Evans reprises his role from Fast & Furious 6 (2013) as Owen Shaw, Deckard's younger brother and a former Special Air Service
(SAS) soldier who formerly opposed Dom's team in Europe, and who helps his brother in rescuing Dom's son. Kristofer Hivju appears as Connor Rhodes, Cipher's
enforcer and right - hand man. Helen Mirren makes an uncredited cameo appearance as Magdalene Shaw, the mother of Deckard and Owen Shaw.
</item 45>

<item 46>
A (Pretty Little Liars)
After the revelation of Mona Vanderwaal as the first and original ``A '', she began receiving visits from someone, known as Red Coat, who offered her a
partnership and together they built up the`` A-Team''. The team had many members but disbanded after the season three finale and Big A began working with a
single ally. The identity of the second ``A '', Red Coat, and the leader of the`` A-Team'' was revealed to be CeCe Drake, while her ally that donned the Black
Widow and other Red Coat disguise was revealed to be Sara Harvey. Five years later, a new mysterious entity arises and begins using Emojis to communicate but
later baptizes themselves as ``A.D. '', while the Liars refer to the anonymous figure as Uber A. Then, in the Series Finale,`` A.D.'' reveals themselves to be
Alex Drake, the twin sister of Spencer.
</item 46>

<item 47>
The Bourne Legacy (film)
The Bourne Legacy is a 2012 American action thriller film directed by Tony Gilroy, and is the fourth installment in the series of films adapted from the "Jason
Bourne" novels originated by Robert Ludlum and continued by Eric Van Lustbader, being preceded by "The Bourne Identity" (2002), "The Bourne Supremacy" (2004),
and "The Bourne Ultimatum" (2007). Although this film has the same title as Van Lustbader's first "Bourne" novel, "The Bourne Legacy", the actual screenplay
bears little resemblance to the novel. Unlike the novel, which features Jason Bourne as the principal character, the film centers on black ops agent Aaron Cross
(played by Jeremy Renner), an original character. In addition to Renner, the film stars Rachel Weisz and Edward Norton.
</item 47>

<item 48>
Suicide of Jason Altom
Jason Altom (6 October 1971 – 15 August 1998) was a Ph.D. student working in the research group of Nobel laureate Elias James Corey at Harvard University. He
killed himself by taking potassium cyanide in 1998, citing in his suicide note "abusive research supervisors" as one reason for taking his life. Altom was
studying a complex natural product and felt enormous pressure to finish the molecule before starting his academic career.
</item 48>

<item 49>
13 Hours: The Secret Soldiers of Benghazi
On January 14, 2015, John Krasinski was cast in the film, to play one of the lead roles, a former US Navy SEAL. On February 3, Pablo Schreiber also signed on to
star in the film, playing Kris "Tanto" Paronto, one of the six-man security team. On February 6, James Badge Dale was set to star, as the leader of the security
team. Max Martini was cast as another member of the security team on February 17, 2015. David Denman signed on to star in the film on March 3, 2015, playing
Boon, an elite sniper. On March 5, 2015, THR reported that Dominic Fumusa also signed on, to play John "Tig" Tiegen, one of the members of the security team,
who is also a former Marine with weapons expertise. Freddie Stroma was added to the cast on March 17, 2015 to play the role of an undercover CIA officer in
Libya. On May 7, 2015, Toby Stephens was set to play Glen "Bub" Doherty, another of the security team members.
</item 49>

<item 50>
Shooter (TV series)
Shooter Promo art Genre Drama Action Thriller Based on Point of Impact by Stephen Hunter Developed by John Hlavin Starring Ryan Phillippe Shantel VanSanten
Cynthia Addai - Robinson Eddie McClintock Omar Epps Josh Stewart Gerald McRaney Composer (s) Bobby Krlic Country of origin United States Original language (s)
English No. of seasons No. of episodes 31 (list of episodes) Production Executive producer (s) Lorenzo di Bonaventura John Hlavin Stephen Levinson Mark Wahlberg
Producer (s) Ryan Phillippe Production location (s) Vancouver, British Columbia Santa Clarita, California Cinematography Michael Eley Jamie Reynoso Editor (s)
Gary D. Roach William Yeh Amy McGrath Zack Arnold Production company (s) Leverage Entertainment Closest to the Hole Productions Universal Cable Productions
Paramount Television Distributor NBCUniversal Television Distribution CBS Television Distribution Release Original network USA Network Original release November
15, 2016 (2016 - 11 - 15) -- September 13, 2018 (2018 - 09 - 13) External links Website
</item 50>
=== END ITEM id=2964492c4178eead ===
