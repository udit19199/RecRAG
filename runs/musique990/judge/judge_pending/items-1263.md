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

This file has 2 items.

=== ITEM id=9463b2463c12d69c ===
Gold sentences and facts:
Sentence 0: Very little is known about the future Consort Dowager Zhao's background. It is known that she was considered very beautiful and was favored by Liu Yan. In 920, she gave birth to his third son Liu Hongdu — who would effectively become his oldest son since Liu Hongdu's older brothers Liu Yaoshu (劉耀樞) and Liu Guitu (劉龜圖) would both die early. During Liu Yan's "Dayou" era (928-942), she would receive the imperial consort title "Zhaoyi" (昭儀).
  Fact 0.0: Very little is known about the future Consort Dowager Zhao's background.
  Fact 0.1: The future Consort Dowager Zhao was considered very beautiful.
  Fact 0.2: The future Consort Dowager Zhao was favored by Liu Yan.
  Fact 0.3: In 920, Consort Dowager Zhao gave birth to Liu Yan's third son, Liu Hongdu.
  Fact 0.4: Liu Hongdu effectively became Liu Yan's oldest son.
  Fact 0.5: Liu Hongdu's older brothers Liu Yaoshu and Liu Guitu both died early.
  Fact 0.6: During Liu Yan's 'Dayou' era (928-942), Consort Dowager Zhao received the imperial consort title 'Zhaoyi' (昭儀).
Sentence 1: Liu Yin (劉隱) (874 – April 4, 911), formally Prince Xiang of Nanhai (南海襄王), later further posthumously honored Emperor Xiang (襄皇帝) with the temple name of Liezong (烈宗) by his younger brother Liu Yan, was a warlord late in the Chinese dynasty Tang Dynasty and Tang's succeeding dynasty Later Liang of the Five Dynasties and Ten Kingdoms period, who ruled Qinghai Circuit (清海, headquartered in modern Guangzhou, Guangdong) as its military governor ("Jiedushi"). It was on the basis of his rule that Liu Yan was later able to establish the state of Southern Han.
  Fact 1.0: Liu Yin (劉隱) lived from 874 to April 4, 911.
  Fact 1.1: Liu Yin was formally Prince Xiang of Nanhai (南海襄王).
  Fact 1.2: Liu Yin was later further posthumously honored as Emperor Xiang (襄皇帝) with the temple name of Liezong (烈宗) by his younger brother Liu Yan.
  Fact 1.3: Liu Yin was a warlord late in the Chinese Tang Dynasty.
  Fact 1.4: Liu Yin was a warlord late in Tang's succeeding dynasty Later Liang of the Five Dynasties and Ten Kingdoms period.
  Fact 1.5: Liu Yin ruled Qinghai Circuit (清海, headquartered in modern Guangzhou, Guangdong) as its military governor ('Jiedushi').
  Fact 1.6: Liu Yan was able to establish the state of Southern Han on the basis of Liu Yin's rule.

Retrieved items:
<item 1>
Qi Jinli
Qi Jinli (; born September 1959) is a Chinese politician who spent most of his career in Henan province. As of December 2014 he was under investigation by the
Communist Party's anti-corruption agency. Previously he served as the Communist Party Secretary of Kaifeng, Deputy Communist Party Secretary and Vice-Mayor of
Luohe, and Deputy Communist Party Secretary of Zhengzhou.
</item 1>

<item 2>
Geng Jimao
Geng Jimao or Keng Chi-mao (; died 1671) was a Chinese prince and military leader, inheriting the title of "Jingnan Prince" (Jingnan wang [靖南王] meaning "Prince
who pacifies the South") from his father Geng Zhongming, along with his lands, and passing it on, in his turn to his son Geng Jingzhong.
</item 2>

<item 3>
Prince Jean of Luxembourg
Prince Jean of Luxembourg (given names: "Jean Félix Marie Guillaume"; born 15 May 1957 at Betzdorf Castle), the second son of Jean, Grand Duke of Luxembourg and
Princess Joséphine-Charlotte of Belgium. He is the twin brother of Princess Margaretha. He frequently goes by the name of Jean Nassau.
</item 3>

<item 4>
Sanoh Thienthong
Sanoh Thienthong has graduated with a Bachelor of Laws degree from the Sripatum University. He is married with Uraiwan Thienthong, who is also a politician.
They have six children together. Among them are Sorawong Thienthong, who is an MP for Sa Kaeo and Surachat Thienthong, who is an MP for Bangkok, after having
been product manager for Thai Beverage, the producer of Beer Chang. Sanoh's nephew and niece, Thanit and Trinuch Thienthong, are both MPs for Sa Kaeo. Moreover,
Thanit serves as a Deputy Interior Minister in Yingluck Shinawatra's cabinet. Sanoh's brother Witthaya was a long-term MP for Sa Kaeo as well (since 1996, all
three Sa Kaeo seats in the House of Representatives have been controlled by members of the Thienthong family), while his sister Kwanruan was a member of the
Senate in 2006.
</item 4>

<item 5>
Nanjing
As the center of the empire, early-Ming Nanjing had worldwide connections. It was home of the admiral Zheng He, who went to sail the Pacific and Indian Oceans,
and it was visited by foreign dignitaries, such as a king from Borneo (Boni 渤泥), who died during his visit to China in 1408. The Tomb of the King of Boni, with
a spirit way and a tortoise stele, was discovered in Yuhuatai District (south of the walled city) in 1958, and has been restored.
</item 5>

<item 6>
Kuo Chun-lin
Kuo Chun-lin (; Japanese romaji:"Kaku Shunrin"; born 2 February 1992) is a Taiwanese baseball pitcher for the Saitama Seibu Lions of Nippon Professional
Baseball (NPB). He attended the National Taiwan University of Physical Education and Sport. Kuo signed with the Lions after pitching for the Chinese Taipei
national baseball team at the 2014 Asian Games, where he earned a silver medal. In November, Kuo won the final of the inaugural World Baseball Softball
Confederation 21U Baseball World Cup by pitching a 9–0 shutout versus Japan. Kuo made his NPB debut against the Orix Buffaloes on March 29, 2015, pitching five
innings, giving up three runs and recording the win. He finished the season with a 3–7 record and 5.31 ERA over 21 games, and resigned with the Lions on
November 18, 2015 for a one-year contract worth at least ¥30 million. Kuo was named to the Chinese Taipei national baseball team for the 2017 World Baseball
Classic. He returned to the Lions in the 2018 season.
</item 6>

<item 7>
Afonso, Duke of Porto
Infante D. Afonso of Braganza, Duke of Porto (; 31 July 1865 in Palace of Ajuda, Lisbon – 21 February 1920 in Naples, Italy) was a Portuguese Infante of the
House of Braganza, the son of King Dom Luis I of Portugal and his wife, Dona Maria Pia of Savoy. From 1908 to the abolition of the Portuguese Monarchy in 1910
he was the Prince Royal of Portugal as heir presumptive to his nephew, King Dom Manuel II.
</item 7>

<item 8>
The Loud House
Lynn Loud, Sr. (voiced by Brian Stepanek) -- He is the father of the Loud children. His whole face is unseen until ``11 Louds a Leapin '. ''Lynn Sr. often
breaks up fights between his children before it goes too far. In addition, Lynn Sr. does all the cooking in the family as he dreams of being a chef and open his
own restaurant someday. In`` Along Came a Sister'', it is revealed that he has a fear of spiders like Leni. In ``Anti-Social, ''it is revealed that he has a
band called the Clang with Kotaro.
</item 8>

<item 9>
Sino-Tibetan relations during the Ming dynasty
Shih-Shan Henry Tsai writes that the Yongle Emperor sent his eunuch Yang Sanbao into Tibet in 1413 to gain the allegiance of various Tibetan princes, while the
Yongle Emperor paid a small fortune in return gifts for tributes in order to maintain the loyalty of neighboring vassal states such as Nepal and Tibet. However,
Van Praag states that Tibetan rulers upheld their own separate relations with the kingdoms of Nepal and Kashmir, and at times "engaged in armed confrontation
with them."
</item 9>

<item 10>
Jason Hu
Hu attended, then known as Big Tiger. He had relatively low friends, but that didn't matter. All that Jason Hu cared about was success. After graduating from
Taichung Municipal First High School, then known as Chu-jen (居仁, Hanyu Pinyin: Juren) High School, Jason Hu attended National Chengchi University where he
studied in the Diplomatic Studies Department, graduating in 1970. He attended the University of South Carolina from 1971–73 and pursued a master's degree in
international studies but had to withdraw due to his father's ailing health. He later studied in the United Kingdom, first to the University of Southampton,
where he studied International Relations, then to Balliol College, University of Oxford, where he received his PhD in International Relations in 1984.
</item 10>

<item 11>
Sino-Tibetan relations during the Ming dynasty
In order to seek out the Karmapa, the Yongle Emperor dispatched his eunuch Hou Xian and the Buddhist monk Zhi Guang (d. 1435) to Tibet. Traveling to Lhasa
either through Qinghai or via the Silk Road to Khotan, Hou Xian and Zhi Guang did not return to Nanjing until 1407.
</item 11>

<item 12>
Zhen Zhen
Zhen Zhen () is a female giant panda born on August 3, 2007 to Bai Yun and Gao Gao at the San Diego Zoo. Her name means "Precious". She is Bai Yun's fourth cub,
and Gao Gao's third. Zhen Zhen has one half sibling, Hua Mei, and four full siblings, Mei Sheng, Su Lin, Yun Zi, and Xiao Liwu. Like her full siblings, Zhen
Zhen was conceived via natural mating.
</item 12>

<item 13>
Hokkien
In 677 (during the reign of Emperor Gaozong), Chen Zheng (陳政), together with his son Chen Yuanguang (陳元光), led a military expedition to pacify the rebellion in
Fujian. They settled in Zhangzhou and brought the Middle Chinese phonology of northern China during the 7th century into Zhangzhou; In 885, (during the reign of
Emperor Xizong of Tang), the two brothers Wang Chao (王潮) and Wang Shenzhi (王審知), led a military expedition force to pacify the Huang Chao rebellion. They
brought the Middle Chinese phonology commonly spoken in Northern China into Zhangzhou. These two waves of migrations from the north generally brought the
language of northern Middle Chinese into the Fujian region. This then gradually evolved into the Zhangzhou dialect.
</item 13>

<item 14>
Sino-Tibetan relations during the Ming dynasty
Kublai Khan did not conquer the Song dynasty in South China until 1279, so Tibet was a component of the early Mongol Empire before it was combined into one of
its descendant empires with the whole of China under the Yuan dynasty (1271–1368). Van Praag writes that this conquest "marked the end of independent China,"
which was then incorporated into the Yuan dynasty that ruled China, Tibet, Mongolia, Korea, parts of Siberia and Upper Burma. Morris Rossabi, a professor of
Asian history at Queens College, City University of New York, writes that "Khubilai wished to be perceived both as the legitimate Khan of Khans of the Mongols
and as the Emperor of China. Though he had, by the early 1260s, become closely identified with China, he still, for a time, claimed universal rule", and yet
"despite his successes in China and Korea, Khubilai was unable to have himself accepted as the Great Khan". Thus, with such limited acceptance of his position
as Great Khan, Kublai Khan increasingly became identified with China and sought support as Emperor of China.
</item 14>

<item 15>
Zhu Yunlai
Zhu Yunlai (; born 1957; in Changsha, Hunan), also known as Levin Zhu, is a Chinese businessman. He is the eldest son of Zhu Rongji, a former Premier of the
People's Republic of China. In 1994, he graduated from the University of Wisconsin, studying atmospheric science.
</item 15>

<item 16>
Qing dynasty
Early during the Taiping Rebellion, Qing forces suffered a series of disastrous defeats culminating in the loss of the regional capital city of Nanjing in 1853.
Shortly thereafter, a Taiping expeditionary force penetrated as far north as the suburbs of Tianjin, the imperial heartlands. In desperation the Qing court
ordered a Chinese official, Zeng Guofan, to organize regional and village militias into an emergency army called tuanlian. Zeng Guofan's strategy was to rely on
local gentry to raise a new type of military organization from those provinces that the Taiping rebels directly threatened. This new force became known as the
Xiang Army, named after the Hunan region where it was raised. The Xiang Army was a hybrid of local militia and a standing army. It was given professional
training, but was paid for out of regional coffers and funds its commanders — mostly members of the Chinese gentry — could muster. The Xiang Army and its
successor, the Huai Army, created by Zeng Guofan's colleague and mentee Li Hongzhang, were collectively called the "Yong Ying" (Brave Camp).
</item 16>

<item 17>
Lin Chih-chieh
Lin Chih-chieh (; born 11 June 1982 in Hualien County, Taiwan) is a Taiwanese professional basketball player of Amis descent. During his career with the Taiwan
Beer club of the Super Basketball League (SBL), Lin has won one Regular Season most valuable player (MVP) award, two back-to-back Championship Series MVP
awards, and two scoring champion titles. Dubbed "The Beast" (野獸) by local media, Lin is renowned for his ability to boost his team's morale by making
sensational plays and is among the most beloved basketball players in Taiwan.
</item 17>

<item 18>
Mandate of Heaven
The prosperous Shang dynasty saw its rule filled with many outstanding accomplishments. Notably, the dynasty lasted for a considerable time during which 31
kings ruled over an extended period of 17 generations. During this period, the dynasty enjoyed a period of peace and tranquility in which citizens could make a
good living. The government was originally able to control most of its internal affairs due to the firm support provided by the people. As time went on,
however, the rulers' abuse of the other social classes led to social unrest and instability. The corruption in this dynasty created the conditions necessary for
a new ruling house to rise -- the Zhou dynasty. Rebellion against the Shang was led by Zhou Wu. They created the Mandate of Heaven to explain their right to
assume rule and presumed that the only way to hold the mandate was to rule well in the eyes of Heaven. They believed that the Shang ruling house had become
morally corrupt, and that the Shang leaders' loss of virtue entitled their own house to take over. The overthrow of the Shang Dynasty, they said, was in
accordance with the mandate given by Heaven.
</item 18>

<item 19>
Sino-Tibetan relations during the Ming dynasty
Chen Qingying, Professor of History and Director of the History Studies Institute under the China Tibetology Research Center in Beijing, writes that the Ming
court conferred new official positions on ex-Yuan Tibetan leaders of the Phachu Kargyu and granted them lower-ranking positions. Of the county (zong or dzong)
leaders of Neiwo Zong and Renbam Zong, Chen states that when "the Emperor learned the actual situation of the Phachu Kargyu, the Ming court then appointed the
main Zong leaders to be senior officers of the Senior Command of Dbus and Gtsang." The official posts that the Ming court established in Tibet, such as senior
and junior commanders, offices of Qianhu (in charge of 1,000 households), and offices of Wanhu (in charge of 10,000 households), were all hereditary positions
according to Chen, but he asserts that "the succession of some important posts still had to be approved by the emperor," while old imperial mandates had to be
returned to the Ming court for renewal.
</item 19>

<item 20>
Gongbo
Gongbo (, died 845 BC) was the third ruler of the ancient Chinese state of Qin, founded when his grandfather Feizi was granted a small fief at Qin by King Xiao
of Zhou. Gongbo succeeded his father, the Marquis of Qin, who died in 848 BC, and ruled for three years. He died in 845 BC and was succeeded by his son Qin
Zhong.
</item 20>

<item 21>
Hod Lisenbee
Lisenbee was born on September 23, 1898, in Clarksville, Tennessee, to John M. Lisenbee and Sarah Adiline Lisenbee, both of Clarksville, the second of six
children. He attended Southwestern Presbyterian University, now Austin Peay State University in Clarksville, Tennessee, and he was married to Ms. Carrie West, a
nurse graduate student. Together they had two daughters.
</item 21>

<item 22>
Ye Rongguang
Ye Rongguang (; born October 3, 1963 in Wenzhou, Zhejiang) is a retired Chinese chess Grandmaster, who in 1990, became the first ever Chinese player to gain the
Grandmaster title. He was for more than ten years the coach of women's world chess champion Zhu Chen. He lives in the Netherlands, and was appointed
Vice-Chairman of the Netherlands Chinese Photographic Society.
</item 22>

<item 23>
Han dynasty
The Han-era family was patrilineal and typically had four to five nuclear family members living in one household. Multiple generations of extended family
members did not occupy the same house, unlike families of later dynasties. According to Confucian family norms, various family members were treated with
different levels of respect and intimacy. For example, there were different accepted time frames for mourning the death of a father versus a paternal uncle.
Arranged marriages were normal, with the father's input on his offspring's spouse being considered more important than the mother's. Monogamous marriages were
also normal, although nobles and high officials were wealthy enough to afford and support concubines as additional lovers. Under certain conditions dictated by
custom, not law, both men and women were able to divorce their spouses and remarry.
</item 23>

<item 24>
Yang Meng
Yang Meng was the third son of Yang Xingmi, a major warlord at the end of Tang Dynasty as the military governor ("Jiedushi") of Huainan Circuit (淮南,
headquartered in modern Yangzhou, Jiangsu). It is not known when he was born, although his immediately older brother Yang Longyan was born in 897 and his
immediately younger brother Yang Pu was born in 900, placing a timeframe on his birth date. His mother's name was not recorded in history.
</item 24>

<item 25>
Xiao Zixian
Xiao Zixian (, 489–537), courtesy name Jingyang (景陽), formally Viscount Jiao of Ningdu (寧都驕子), was a historian and author, best known for producing the "Book of
Qi".
</item 25>

<item 26>
Sino-Tibetan relations during the Ming dynasty
Wang and Nyima state that after the official title "Education Minister" was granted to Tai Situ Changchub Gyaltsen (1302–1364) by the Yuan court, this title
appeared frequently with his name in various Tibetan texts, while his Tibetan title "Degsi" (sic properly sde-srid or desi) is seldom mentioned. Wang and Nyima
take this to mean that "even in the later period of the Yuan dynasty, the Yuan imperial court and the Phagmodrupa Dynasty maintained a Central-local government
relation." The Tai Situpa is even supposed to have written in his will: "In the past I received loving care from the emperor in the east. If the emperor
continues to care for us, please follow his edicts and the imperial envoy should be well received."
</item 26>

<item 27>
Boxer from Shantung
The Boxer from Shantung is a 1972 Hong Kong kung fu film directed by Chang Cheh and Pao Hsueh-li, and starring Chen Kuan-tai, Ching Li and guest stars David
Chiang.
</item 27>

<item 28>
Twin of Brothers
Twin of Brothers is a 2004 Hong Kong television series based on the novel of the same Chinese title by Wong Yee. It was broadcast on TVB.
</item 28>

<item 29>
Latter Deposed Emperor of Liu Song
The Latter Deposed Emperor of Liu Song ((劉)宋後廢帝, also known as Emperor Houfei) (1 March 463 – 1 August 477), also known by posthumous demoted title of Prince of
Cangwu (蒼梧王), personal name Liu Yu (劉昱), courtesy name Derong (德融), nickname Huizhen (慧震), was an emperor of the Chinese dynasty Liu Song.
</item 29>

<item 30>
1989 Tiananmen Square protests
Party and government leaders Name Position (s) in 1989 Deng Xiaoping Chairman of the Central Military Commission; de facto ``paramount leader ''Chen Yun
Chairman of the CPC Central Advisory Commission Zhao Ziyang General Secretary of the Communist Party of China First Vice-Chairman of the Central Military
Commission Li Peng Premier of the People's Republic of China Qiao Shi Secretary of the CPC Central Commission for Discipline Inspection Secretary of the CPC
Political and Legislative Affairs Committee Hu Qili First Secretary of the Secretariat of the Communist Party Yao Yilin First Vice Premier of the People's
Republic of China Yang Shangkun President of the People's Republic of China Vice-Chairman of the Central Military Commission Li Xiannian Chairman of the
Conference National Committee Wan Li Chairman of the Congress Standing Committee Wang Zhen Vice President of the People's Republic of China Jiang Zemin
Communist Party Shanghai Municipal Secretary Li Ximing Communist Party Beijing Municipal Secretary Zhu Rongji Mayor of Shanghai Chen Xitong Mayor of Beijing Hu
Jintao Communist Party Tibet Regional Secretary Wen Jiabao Chief of the General Office of the Communist Party of China Bold text indicates membership in the
Politburo Standing Committee Italics text indicates Great Eminent Officials
</item 30>

<item 31>
Consort Chen Farong
Emperor Ming died in 472, and was succeeded by his son Liu Yu (Emperor Houfei). Because Liu Zhun, as the emperor's brother, carried the title of Prince of
Ancheng, Consort Chen was honored as the Princess Dowager of Ancheng. After the impulsive and violent Emperor Houfei was assassinated in 477, the general Xiao
Daocheng effectively took over the government and made Liu Zhun a puppet emperor. Consort Chen, as the emperor's mother, was honored as "Consort Dowager" (皇太妃)
but not as empress dowager—that title belonged to Emperor Ming's wife Empress Wang. Xiao forced Emperor Shun to yield the throne to him in 479, ending Liu Song
and starting Southern Qi, and Emperor Shun was created the Prince of Ruyin. Accordingly, Consort Chen became known as the Princess Dowager of Ruyin. Later that
year, the former Emperor Shun was killed by soldiers who were supposed to protect him, and Xiao then ordered a general killing of the Liu clan. It appeared
unlikely that Consort Chen would have been killed in the slaughter, although it is not known when she died.
</item 31>

<item 32>
Yuan dynasty
Advances in polynomial algebra were made by mathematicians during the Yuan era. The mathematician Zhu Shijie (1249–1314) solved simultaneous equations with up
to four unknowns using a rectangular array of coefficients, equivalent to modern matrices. Zhu used a method of elimination to reduce the simultaneous equations
to a single equation with only one unknown. His method is described in the Jade Mirror of the Four Unknowns, written in 1303. The opening pages contain a
diagram of Pascal's triangle. The summation of a finite arithmetic series is also covered in the book.
</item 32>

<item 33>
Julia the Younger
Her younger sister Agrippina the Elder and youngest full brother, Marcus Vipsanius Agrippa Postumus, were named after their natural father only until Agrippa
Postumus was adopted by Augustus as "Marcus Julius Caesar Agrippa Postumus". Likewise, her eldest half-sisters, Vipsania Agrippina and Vipsania Marcella, were
named after their father. Her younger half-brother, unnamed in contemporary sources, was later sometimes dubbed "Tiberillus," after his father Tiberius, and
died young.
</item 33>

<item 34>
Pak Nam-gi
Pak Nam-gi or Park Nam-ki (21 February 1934 – 17 March 2010) was, until as late as January 2010, Director of the Planning and Finance Department of the ruling
party of North Korea. There are doubts about his date of birth, with at least two unattributed sources reporting it as 21 February 1934 or sometime in 1928
respectively.
</item 34>

<item 35>
Xiao Liwu
Xiao Liwu is the sixth cub born to his mother Bai Yun, and the fifth for his father Gao Gao. He has one half-sister, Hua Mei, through Bai Yun. He also has two
full brothers, Mei Sheng and Yun Zi, and two full sisters, Su Lin and Zhen Zhen. Like his full siblings, he was conceived via natural mating.
</item 35>

<item 36>
Yuan Can
Yuan Can (420–477), originally named Yuan Minsun, courtesy name Jingqian, was a high-level official of the Liu Song dynasty who, near the end of the dynasty,
made a futile attempt to prevent the general Xiao Daocheng from gaining sufficient power to take the throne.
</item 36>

<item 37>
Abu Bakr Atiku
Abu Bakr Atiku dan Shehu was born to the second wife of Usman dan Fodio in 1782. He was involved, as were all his siblings, in studies directed by his father in
Degel until the family and some followers were exiled in 1804. Like his brother Muhammed Bello and his sister Nana Asma’u, he dedicated significant part of his
early years to study and wrote poetry, history, and on Islamic studies. Many of his works of history and poetry survive and are considered key texts of the era.
</item 37>

<item 38>
Sino-Tibetan relations during the Ming dynasty
During his travels beginning in 1403, Deshin Shekpa was induced by further exhortations by the Ming court to visit Nanjing by April 10, 1407. Norbu writes that
the Yongle Emperor, following the tradition of Mongol emperors and their reverence for the Sakya lamas, showed an enormous amount of deference towards Deshin
Shekpa. The Yongle Emperor came out of the palace in Nanjing to greet the Karmapa and did not require him to kowtow like a tributary vassal. According to Karma
Thinley, the emperor gave the Karmapa the place of honor at his left, and on a higher throne than his own. Rossabi and others describe a similar arrangement
made by Kublai Khan and the Sakya Phagpa lama, writing that Kublai would "sit on a lower platform than the Tibetan cleric" when receiving religious instructions
from him.
</item 38>

<item 39>
Nanjing
Zhu Yousong, however, fared a lot worse than his ancestor Zhu Yuanzhang three centuries earlier. Beset by factional conflicts, his regime could not offer
effective resistance to Qing forces, when the Qing army, led by the Manchu prince Dodo approached Jiangnan the next spring. Days after Yangzhou fell to the
Manchus in late May 1645, the Hongguang Emperor fled Nanjing, and the imperial Ming Palace was looted by local residents. On June 6, Dodo's troops approached
Nanjing, and the commander of the city's garrison, Zhao the Earl of Xincheng, promptly surrendered the city to them. The Manchus soon ordered all male residents
of the city to shave their heads in the Manchu queue way. They requisitioned a large section of the city for the bannermen's cantonment, and destroyed the
former imperial Ming Palace, but otherwise the city was spared the mass murders and destruction that befell Yangzhou.
</item 39>

<item 40>
Larry Richardson
Larry Richardson (August 9, 1927- June 17, 2007) was an American bluegrass and old time banjoist and guitarist from Galax, Virginia. He is known for his work
with the Lonesome Pine Fiddlers, Bill Monroe and His Bluegrass Boys, and the Blue Ridge Boys.
</item 40>

<item 41>
Ran Zhi
Ran Zhi, as Ran Min's oldest son, was created crown prince when he proclaimed the new state in 350 after overthrowing the Later Zhao emperor Shi Jian and
declared himself emperor. He created Ran Zhi's mother Lady Dong empress. After he was captured and executed by Former Yan's prince Murong Jun in 352, Empress
Dong tried to hold out but was eventually forced to surrender. Murong Jun created her the Lady Fengxi and created Ran Zhi the Marquess of Haibin. In 354, the
Former Yan official Song Bin (宋斌) was accused of leading a plot to have Ran Zhi made emperor, and it was said that all who were involved were executed —
implying, but not explicitly stating, that Ran Zhi was executed as well. A number of officials named Ran during the later Northern Wei Dynasty claimed descent
from Ran Min, presumably through Ran Zhi.
</item 41>

<item 42>
Liu Yin (Han Zhao)
Liu Yin (劉胤) (died 329), courtesy name Yisun (義孫), was an imperial prince of the Chinese/Xiongnu state Han Zhao, who, following his father Liu Yao's capture by
rival Later Zhao, tried to maintain the state with his brother, the crown prince Liu Xi, but was unsuccessful and killed by Later Zhao.
</item 42>

<item 43>
Julia Livilla
Julia Livilla was the youngest great-granddaughter of Emperor Augustus, great-niece and adoptive granddaughter of the Emperor Tiberius, sister of the Emperor
Caligula, niece of the Emperor Claudius, and through her eldest sister Agrippina the Younger, maternal aunt of the Emperor Nero. In most ancient literary
sources, on inscriptions and on coins, she is simply called "Julia". It is possible that she dropped the use of her cognomen after the "damnatio memoriae" of
her paternal aunt Livilla (sister of Germanicus and Claudius) after whom she was named. However, on her sepulchral inscription, she is explicitly named
"Livilla, daughter of Germanicus", which suggests that in her time she was called either "Julia" or "Livilla".
</item 43>

<item 44>
Cao (state)
Later on, the States of Cao and Song became hostile towards each other. Duke Jing of Song captured Duke Dao of Cao in 515 BC and held him prisoner until his
death. Thereafter, disorder broke out in Cao and Duke Dao's successors Duke Sheng of Cao and Duke Yin of Cao were killed one after another. Duke Fei of Cao
became ruler and betrayed the State of Jin by invading the State of Song. As a result, Duke Jing of Song attacked Cao. No troops from the State of Jin came to
the rescue such that the State of Cao was exterminated in 487 BC after the capture of Duke Fei of Cao.
</item 44>

<item 45>
Marquis Xi of Cai
Marquis Xi of Cai (蔡釐侯) (died 761 BC), given name Suǒshi (所事), was the eight ruler of the State of Cai from 809 BC to 761 BC. He was the only known son of
Marquis Yi of Cai (蔡夷侯), his predecessor. His reign lasted for 48 years, the longest reign in Cai history. He was succeeded by his son.
</item 45>

<item 46>
Liu Yin (Southern Han)
Liu Yin (劉隱) (874 – April 4, 911), formally Prince Xiang of Nanhai (南海襄王), later further posthumously honored Emperor Xiang (襄皇帝) with the temple name of
Liezong (烈宗) by his younger brother Liu Yan, was a warlord late in the Chinese dynasty Tang Dynasty and Tang's succeeding dynasty Later Liang of the Five
Dynasties and Ten Kingdoms period, who ruled Qinghai Circuit (清海, headquartered in modern Guangzhou, Guangdong) as its military governor ("Jiedushi"). It was on
the basis of his rule that Liu Yan was later able to establish the state of Southern Han.
</item 46>

<item 47>
Anhua Gao
Anhua Gao was born in 1949 in Nanjing, Jiangsu Province, China. Gao's parents were both veteran Communists, and People's Liberation Army (PLA) high officials.
Both parents died when Gao was a small child, of a combination of the effects of malnutrition and very poor medical care. After their deaths, they were hailed
as revolutionary martyrs by the Maoist government, a title which protected Gao and her siblings from the worst excesses of the Cultural Revolution but did not
spare Gao extreme hardship, persecution and even torture.
</item 47>

<item 48>
Zheng He
Zheng He (Chinese: 鄭和; 1371 -- 1433 or 1435) was a Chinese mariner, explorer, diplomat, fleet admiral, and enslaved court eunuch during China's early Ming
dynasty. He was originally born as Ma He in a Muslim family, later adopted the conferred surname Zheng from Emperor Yongle. Zheng commanded expeditionary
voyages to Southeast Asia, South Asia, Western Asia, and East Africa from 1405 to 1433. His larger ships stretched 120 meters or more in length. These carried
hundreds of sailors on four tiers of decks.
</item 48>

<item 49>
Marty McFly
Marty McFly is the youngest of three children of George McFly and Lorraine Baines-McFly. He has a brother, Dave McFly, and a sister, Linda McFly. In addition,
he has an uncle, Joey, who is serving a prison sentence in 1985 and is denied parole.
</item 49>

<item 50>
Liu Piguang
Liu Piguang (; died 154 BC) was the ninth son of Liu Fei and grandson of Emperor Gaozu of Han. When Liu Ze, Prince of Qi, died without an heir in 165 BC,
Emperor Wen of Han divided the Qi territory in the land among the living sons of Liu Fei. In 164, Piguang was named Prince of Jinan and received part of the
former Qi land. In 154 BC, he joined the Rebellion of the Seven States initiated by Liu Pi, Prince of Wu. Piguang was defeated and killed in battle with
generals Dou Ying and Zhou Yafu. His land was returned to Han and his title was abolished.
</item 50>

<item 51>
Roberto Irineu Marinho
Roberto Irineu Marinho was born in Rio de Janeiro, RJ, the eldest son of three of the late Roberto Marinho.
</item 51>

<item 52>
Tseng Chia-min
Tseng Chia-min (; born May 7, 1983 in Taiwan) is a former Taiwanese professional baseball player who had played for Brother Elephants of Chinese Professional
Baseball League (CPBL). His cousin, Chen Chih-yuan(陳致遠), is also former professional baseball player.
</item 52>

<item 53>
Consort Dowager Zhao
Very little is known about the future Consort Dowager Zhao's background. It is known that she was considered very beautiful and was favored by Liu Yan. In 920,
she gave birth to his third son Liu Hongdu — who would effectively become his oldest son since Liu Hongdu's older brothers Liu Yaoshu (劉耀樞) and Liu Guitu (劉龜圖)
would both die early. During Liu Yan's "Dayou" era (928-942), she would receive the imperial consort title "Zhaoyi" (昭儀).
</item 53>

<item 54>
Sino-Tibetan relations during the Ming dynasty
According to Chen, the Ming officer of Hezhou (modern day Linxia) informed the Hongwu Emperor that the general situation in Dbus and Gtsang "was under control,"
and so he suggested to the emperor that he offer the second Phagmodru ruler, Jamyang Shakya Gyaltsen, an official title. According to the Records of the
Founding Emperor, the Hongwu Emperor issued an edict granting the title "Initiation State Master" to Sagya Gyaincain, while the latter sent envoys to the Ming
court to hand over his jade seal of authority along with tribute of colored silk and satin, statues of the Buddha, Buddhist scriptures, and sarira.
</item 54>

<item 55>
Huang (surname)
Huang or Hwang or Hoang Chinese character representing Huang Romanization Huáng (Mandarin) Hwang (Korean) Huỳnh or Hoàng (Vietnamese) Oey or Ung (Hokkien and
Teochew) Uy (Hokkien: Philippines) Ooi or Hûin (Hakka) Waan (Shanghainese) Wong (Cantonese) Wee (Hainanese) OENG or EUNG (Cambodia) Language (s) Chinese Origin
Region of origin China Meaning Huang Kingdom or Yellow
</item 55>

<item 56>
Liu Rushi
Liu Rushi (; 1618–1664), also known as Liu Shi, Liu Yin and Yang Yin, was a Chinese courtesan and poet in the late Ming dynasty who married Qian Qianyi at the
age of 25. She committed suicide on the death of her husband. She famously exchanged verses with Chen Zilong, and was noted for her painting.
</item 56>

<item 57>
Saad bin Laden
Sa'ad bin Osama bin Muhammad bin 'Awad bin Laden (; 1979 - 2009), better known as Saad bin Laden, was one of Osama bin Laden's sons. He continued in his
father's footsteps by being active in Al Qaeda, and was being groomed to be his heir apparent. He was killed in an American drone strike in 2009.
</item 57>

<item 58>
Emperor Yuan of Liang
Emperor Yuan of Liang () (16 September 508 – 27 January 555), personal name Xiao Yi (蕭繹), courtesy name Shicheng (世誠), nickname Qifu (七符), was an emperor of the
Chinese Liang Dynasty. After his father Emperor Wu and brother Emperor Jianwen were successively taken hostage and controlled by the rebel general Hou Jing,
Xiao Yi was largely viewed as the "de facto" leader of Liang, and after defeating Hou in 552 declared himself emperor. In 554, after offending Yuwen Tai, the
paramount general of rival Western Wei, Western Wei forces descended on and captured his capital Jiangling (江陵, in modern Jingzhou, Hubei), executing him and
instead declaring his nephew Xiao Cha (Emperor Xuan) the Emperor of Liang.
</item 58>

<item 59>
Nanjing
Over two centuries after the removal of the capital to Beijing, Nanjing was destined to become the capital of a Ming emperor one more time. After the fall of
Beijing to Li Zicheng's rebel forces and then to the Manchu-led Qing dynasty in the spring of 1644, the Ming prince Zhu Yousong was enthroned in Nanjing in June
1644 as the Hongguang Emperor. His short reign was described by later historians as the first reign of the so-called Southern Ming dynasty.
</item 59>

<item 60>
Xiao Zixian
Xiao Zixian's grandfather was Xiao Daocheng (Emperor Gao of Southern Qi), and his father was Emperor Gao's second son Xiao Ni the Prince of Yuzhang.
</item 60>

<item 61>
Charles Mingus
Charles Mingus was born in Nogales, Arizona. His father, Charles Mingus Sr., was a sergeant in the U.S. Army. Mingus was largely raised in the Watts area of Los
Angeles. His maternal grandfather was a Chinese British subject from Hong Kong, and his maternal grandmother was an African-American from the southern United
States. Mingus was the third great-grandson of the family's founding patriarch who was, by most accounts, a German immigrant. His ancestors included German
American, African American, and Native American.
</item 61>

<item 62>
Nanjing
Archaeological discovery shows that "Nanjing Man" lived in more than 500 thousand years ago. Zun, a kind of wine vessel, was found to exist in Beiyinyangying
culture of Nanjing in about 5000 years ago. In the late period of Shang dynasty, Taibo of Zhou came to Jiangnan and established Wu state, and the first stop is
in Nanjing area according to some historians based on discoveries in Taowu and Hushu culture. According to legend,[which?] Fuchai, King of the State of Wu,
founded a fort named Yecheng (冶城) in today's Nanjing area in 495 BC. Later in 473 BC, the State of Yue conquered Wu and constructed the fort of Yuecheng (越城) on
the outskirts of the present-day Zhonghua Gate. In 333 BC, after eliminating the State of Yue, the State of Chu built Jinling Yi (金陵邑) in the western part of
present-day Nanjing. It was renamed Moling (秣陵) during reign of Qin Shi Huang. Since then, the city experienced destruction and renewal many times.
</item 62>

<item 63>
Abubakar Ibn Umar Garba
Abubakar Ibn Umar Garbai El-Kanemi of Borno (born 1957) is the Shehu, or traditional ruler, of the Borno Emirate in northeast Nigeria.
</item 63>

<item 64>
Qin Zhong
Qin Zhong or Zhong of Qin (, died 822 BC) was the fourth ruler of the state of Qin (r. 844 to 822 BC) during China's Zhou dynasty. Qin at the time was a small
fief that had been granted to his great-grandfather Feizi for his work breeding horses for King Xiao of Zhou. Qin Zhong succeeded his father Gongbo, who died in
845 BC. Their ancestral name was Ying ().
</item 64>

<item 65>
Lilian Turner
Lilian Turner (21 August 1867 – 25 August 1956), born Lilian Wattnall Burwell, was the elder sister of Ethel Turner and the daughter of Bennett George and Sarah
Jane Burwell. Bennett George Burwell died when Lilian was still a young child, and her mother married a widower, Henry Turner, a year later. Both Lilian and
Ethel would later take their step-father's name for their professional writing careers. Sarah and Henry had a daughter, Jeannie Rose (born 1873), but Henry died
suddenly in 1878. The following year, Sarah took her three daughters to Australia, where she met and married Charles Cope in Sydney.
</item 65>

<item 66>
Ko Yong-hui
Ko Yong-hui (; 26 June 1952 – 13 August 2004), also spelled Ko Young-hee, was the North Korean supreme leader Kim Jong-il's consort and the mother of North
Korea's current leader, Kim Jong-un. Within North Korea she is only referred to by titles, such as "The Respected Mother who is the Most Faithful and Loyal
'Subject' to the Dear Leader Comrade Supreme Commander", "The Mother of Pyongyang", and "The Mother of Great Songun Korea."
</item 66>

<item 67>
Gao Wei
In 565, with astrological signs indicating that the imperial position should be changed, Emperor Wucheng's favored officials He Shikai and Zu Ting, wanting to
ingratiate themselves with Empress Hu and Gao Wei as well, suggested that Emperor Wucheng avoid the ill fortune by passing the throne to Gao Wei. Emperor
Wucheng agreed, and Gao Wei, at age eight, became emperor, although Emperor Wucheng, carrying the title of "Taishang Huang" (retired emperor), retained the
actual powers. Emperor Wucheng created Gao Wei's wife Crown Princess Hulü empress.
</item 67>

<item 68>
Lijia Zhang
Lijia Zhang or Zhang Lijia (born in May 1, 1964 in Nanjing) is a writer, journalist and public speaker. She describes herself as a communicator between China
and the world and has given talks at conferences about contemporary China and lectured at many top universities including Stanford and Harvard and the
University of Sydney.
</item 68>

<item 69>
Omar bin Laden
Omar bin Osama bin Mohammed bin Awad bin Laden (, "ʿUmar bin ʾUsāmah bin Muḥammad bin ʿAwaḍ bin Lādin"; born March 1, 1982), better known as Omar bin Laden, is
one of the sons of Osama bin Laden and his first wife and first cousin Najwa Ghanem (see Bin Laden family). He is the fourth-eldest son among 20 children of
Osama bin Laden. Older reports have described Omar and his brother Abdallah bin Laden as nephews or cousins of Osama bin Laden.
</item 69>

<item 70>
Zhang Yaoling
Zhang Yaoling was the oldest son of his father Zhang Chonghua (Duke Jinglie) and therefore was designated his heir apparent. When Zhang Chonghua died in 353, he
succeeded Zhang Chonghua as the ruler of Former Liang (with the title Duke of Xiping), but actual power was in the hands of his uncle, Zhang Zuo the Marquess of
Changning. In early 354, Zhang Zuo, who had carried on an affair with Zhang Chonghua's mother Princess Dowager Ma, gained her support to take over as ruler, and
Zhang Yaoling was demoted to the title of Marquess of Liangning.
</item 70>

<item 71>
Sino-Tibetan relations during the Ming dynasty
As evident in his imperial edicts, the Hongwu Emperor was well aware of the Buddhist link between Tibet and China and wanted to foster it. Rolpe Dorje, 4th
Karmapa Lama (1340–1383) rejected the Hongwu Emperor's invitation, although he did send some disciples as envoys to the court in Nanjing. The Hongwu Emperor
also entrusted his guru Zongluo, one of many Buddhist monks at court, to head a religious mission into Tibet in 1378–1382 in order to obtain Buddhist texts.
</item 71>

<item 72>
Yu Lihua
Yu Lihua was born in Shanghai and went to university in Taiwan, taking history at National Taiwan University. Then she went to the United States to do a
graduate degree in journalism at UCLA and then to teach Chinese literature in the Department of Comparative University at the State University of New York.
</item 72>

<item 73>
Alexander Aris
Alexander Aris Myint San Aung (, ; born 12 April 1973) is an English civil rights activist. Alexander Aris is the elder son of Aung San Suu Kyi and Michael
Aris. He is also a grandson of Aung San, who achieved the Independence Of Myanmar (although he was assassinated in 1947, one year before the Independence)
</item 73>

<item 74>
Qing dynasty
Yet controlling the "Mandate of Heaven" was a daunting task. The vastness of China's territory meant that there were only enough banner troops to garrison key
cities forming the backbone of a defense network that relied heavily on surrendered Ming soldiers. In addition, three surrendered Ming generals were singled out
for their contributions to the establishment of the Qing dynasty, ennobled as feudal princes (藩王), and given governorships over vast territories in Southern
China. The chief of these was Wu Sangui, who was given the provinces of Yunnan and Guizhou, while generals Shang Kexi and Geng Jingzhong were given Guangdong
and Fujian provinces respectively.
</item 74>

<item 75>
History of Beijing
The city of Beijing has a long and rich history that dates back over 3,000 years. Prior to the unification of China by the First Emperor in 221 BC, Beijing had
been for centuries the capital of the ancient states of Ji and Yan. During the first millennia of imperial rule, Beijing was a provincial city in northern
China. Its stature grew in the 10th to the 13th centuries when the nomadic Khitan and forest - dwelling Jurchen peoples from beyond the Great Wall expanded
southward and made the city a capital of their dynasties, the Liao and Jin. When Kublai Khan made Dadu the capital of the Mongol - led Yuan dynasty (1279 --
1368), all of China was ruled from Beijing for the first time.
</item 75>

<item 76>
Sultan bin Saud
Sultan bin Saud bin Abdulaziz Al-Saud is the son of King Saud and the grandson of King Abdulaziz the first monarch of Saudi Arabia. His mother was Munirah Al
Haboot Al Mutairi. He is the brother of Prince Abdulrahman bin Saud, the godfather of Al-Nasr, and the uncle of Prince Faisal bin Abdulrahman Al Saud and Mamdoh
bin Abdulrahman bin Saud, two of Al-Nasr presidents.
</item 76>

<item 77>
Ian Brownlie
Sir Ian Brownlie (19 September 1932, Liverpool – 3 January 2010, Cairo) was a British practising barrister, specialising in international law. After an
education at Hertford College, Oxford, he was called to the Bar by Gray's Inn in 1958 and was a tenant at Blackstone Chambers from 1983 until his death on 3
January 2010. He was a member of the Communist Party until the Soviet Union's invasion of Czechoslovakia in 1968.
</item 77>

<item 78>
Chen Peisi
Chen's father Chen Qiang named him Chen Peisi after Pest, when he performed "The White-Haired Girl" in Budapest, Hungary in 1951. The pronunciation of
"Budapest" in Mandarin Chinese is "". Chen's father named his elder brother Chen Buda ().
</item 78>

<item 79>
Hong Liangji
Hong Liangji (, 1746–1809), courtesy names Junzhi (君直) and Zhicun (稚存), was a Chinese scholar, statesman, political theorist, and philosopher. He was most
famous for his critical essay to the Jiaqing Emperor, which resulted in his banishment to Yili in Xinjiang. In modern times, he is best remembered for his essay
"Zhi Ping Pian" (, "On Governance and Well-being of the Empire") on population growth and its sociopolitical consequence, in which he raised many of the same
issues that were raised by Malthus writing during the same period in England.
</item 79>

<item 80>
David Lee (still photographer)
He is the younger brother of film director Spike Lee, and has done the still photography for all of his older brother's feature films with the exception of "Get
on the Bus" and "He Got Game". Other films he has done still photography for include "The Preacher's Wife", "The Best Man", "Pollock", "Made", "Eternal Sunshine
of the Spotless Mind", "American Gangster" and the television series "The Wire".
</item 80>

<item 81>
Princess Pingyi
It is not known when she was born to Yuan Dan (元亶) the Prince of Qinghe, a grandson of Emperor Xiaowen, but what is known is that during the reign of Emperor
Xiaowu (532-535), she was created the Princess Pingyi. In 534, Emperor Xiaowu, seeking to escape the grasp of Gao Huan, fled west from the capital Luoyang to
the domain of the independent general Yuwen Tai. Gao Huan subsequently made her brother Yuan Shanjian emperor (as Emperor Xiaojing), signifying a division of
Northern Wei into Eastern Wei (with Emperor Xiaojing as emperor) and Western Wei (with Emperor Xiaowu as emperor). She was subsequently given to Gao Huan's son
Gao Cheng as his wife, although the date of the marriage is not known.
</item 81>

<item 82>
Wang Shen'ai
Wang Shen'ai was the daughter of the official Wang Xianzhi, the son of the famed official and calligrapher Wang Xizhi. Her mother Princess Xin'an was the
daughter of Emperor Jianwen, making her and her husband cousins. In 396, while he was still crown prince under his father Emperor Xiaowu, they married, and she
became crown empress. She was 12, and he was 14. As he was described to be so developmentally disabled that he could not speak or dress himself, or express
whether he was full or hungry, it was unlikely that their marriage was consummated; in any case, they had no children. Later that year, after Emperor Xiaowu was
killed by his concubine Honoured Lady Zhang after humiliating her, Emperor An became emperor. In 397, she was created empress.
</item 82>

<item 83>
Keep Cool (film)
Keep Cool () is a 1997 Chinese black comedy directed by Zhang Yimou and adapted from the novel "Evening Papers News" by Shu Ping. The film about a bookseller in
love in 1990s Beijing, marked a move away from earlier period pictures of Zhang's earlier work to a more realistic Cinéma vérité-like period in his career that
also saw him make "Happy Times" (2000) and "Not One Less" (1999). "Keep Cool" also marked only the second time Zhang placed his film in the modern era and the
first time Zhang did not work with actress Gong Li.
</item 83>

<item 84>
Tang dynasty
Zhu Wen, originally a salt smuggler who had served under the rebel Huang Chao, surrendered to Tang forces. By helping to defeat Huang, he was renamed Zhu
Quanzhong and granted a series of rapid military promotions to military governor of Xuanwu Circuit. Zhu later conquered many circuits and became the most
powerful warlord. In 903 he controlled the imperial court and forced Emperor Zhaozong of Tang moved the capital to Luoyang, preparing to take the throne
himself. In 904 Zhu assassinated Emperor Zhaozong to replace him with the emperor's young son Emperor Ai of Tang. In 905 Zhu executed 9 brothers of Emperor Ai
as well as many officials and Empress Dowager He. In 907 the Tang dynasty was ended when Zhu deposed the Emperor Ai and took the throne for himself (known
posthumously as Emperor Taizu of Later Liang). He established the Later Liang, which inaugurated the Five Dynasties and Ten Kingdoms period. A year later Zhu
had the deposed Emperor Ai poisoned to death.
</item 84>

<item 85>
Li Kening
It is not known where or when Li Kening was born, but it is known that he was Li Keyong's youngest brother and therefore would have been born after 856, when Li
Keyong was born. Their father was the ethnic Shatuo general Li Guochang, whose name was originally Zhuye Chixin but was later bestowed the Tang Dynasty imperial
clan name of Li and a new name of Guochang, but because Li Kening's birth year is unknown, it is not known whether he would have been born with the name of Li
or Zhuye. He was said to be kind and filially pious, and (despite his eventual fate) described to be the most virtuous among Li Keyong's brothers and cousins.
</item 85>

<item 86>
Sino-Tibetan relations during the Ming dynasty
In 1368, a Han Chinese revolt known as the Red Turban Rebellion toppled the Mongol Yuan dynasty in China. Zhu Yuanzhang then established the Ming dynasty,
ruling as the Hongwu Emperor (r. 1368–1398). It is not clear how much the early Ming court understood the civil war going on in Tibet between rival religious
sects, but the first emperor was anxious to avoid the same trouble that Tibet had caused for the Tang dynasty. Instead of recognizing the Phagmodru ruler, the
Hongwu Emperor sided with the Karmapa of the nearer Kham region and southeastern Tibet, sending envoys out in the winter of 1372–1373 to ask the Yuan
officeholders to renew their titles for the new Ming court.
</item 86>

<item 87>
Liu Ju
Liu Ju (; 128–91 BC), formally known as Crown Prince Wei (衛太子) and posthumously as Crown Prince Li (戾太子, literally "the Unrepentant Crown Prince") was a Western
Han Dynasty crown prince. He was the eldest son and the heir apparent to his father, Emperor Wu of Han, until his death at age 38 during the political turmoil
in 91 BC. Contrary to his less-than-flattering posthumous name, Liu Ju was generally regarded by historians as a well-mannered, benevolent, morally upright man
who, by circumstances out of his control, was forced into an uprising against his father's army and died as a consequence of the rebellion.
</item 87>

<item 88>
Infante Henrique, Duke of Coimbra
D. Infante Henrique, Duke of Coimbra (6 November 1949 – 14 February 2017) was an Infante of Portugal and a member of the former Portuguese Royal Family as the
youngest son of Duarte Nuno, Duke of Braganza, and Princess Maria Francisca of Orléans-Braganza. Infante Henrique was fifth in the line of succession to the
former Portuguese throne at the time of his death. His elder brother, Duarte Pio, Duke of Braganza, is head of the House of Braganza, which ruled Portugal until
1910.
</item 88>

<item 89>
Sino-Tibetan relations during the Ming dynasty
In his usurpation of the throne from the Jianwen Emperor (r. 1398–1402), the Yongle Emperor was aided by the Buddhist monk Yao Guangxiao, and like his father,
the Hongwu Emperor, the Yongle Emperor was "well-disposed towards Buddhism", claims Rossabi. On March 10, 1403, the Yongle Emperor invited Deshin Shekpa, 5th
Karmapa Lama (1384–1415), to his court, even though the fourth Karmapa had rejected the invitation of the Hongwu Emperor. A Tibetan translation in the 16th
century preserves the letter of the Yongle Emperor, which the Association for Asian Studies notes is polite and complimentary towards the Karmapa. The letter of
invitation reads,
</item 89>

<item 90>
Bai Yun
Bai Yun (; born September 7, 1991) is a female giant panda sheltered at the San Diego Zoo. Bai Yun was the first successful birth of a giant panda at the Wolong
Giant Panda Research Center in China. She has been at the San Diego Zoo since September 10, 1996. Bai Yun gave birth to her sixth cub in 2012 since arriving at
the San Diego Zoo, considered the most surviving pandas born at a breeding facility outside of native China. Bai Yun returned to China with her sixth cub in
May, 2019, as the 23-year conservation loan of the pandas came to an end between China and San Diego Zoo Global.
</item 90>

<item 91>
Consort Yujiulü
Consort Yujiulü (郁久閭椒房, personal name unknown) (died 452), formally Empress Gong (恭皇后, literally "the respectful empress"), was a consort of Tuoba Huang (Crown
Prince Jingmu), a crown prince of the Chinese/Xianbei dynasty Northern Wei. She was the mother of Emperor Wencheng.
</item 91>

<item 92>
Princess Pei
Princess Pei (裴王后, personal name unknown) (died 354) was the wife of the Chinese state Former Liang's ruler Zhang Chonghua. Very little is known about her,
including when Zhang Chonghua made her his princess. After Zhang Chonghua's death in 353, Zhang Chonghua's brother Zhang Zuo served as regent, and in early 354,
he formally took over the role of ruler, with the approval of the mother of Zhang Chonghua, Princess Dowager Ma (who was said to have had an affair with him).
He then, for reasons unknown, executed Princess Pei.
</item 92>

<item 93>
Siddhi Savetsila
Siddhi Savetsila was born in Bangkok. He comes from an aristocratic background. His father was a high-ranking official in the royal government. His paternal
grandfather was Henry Alabaster who was the British consul in Siam during the reign of King Rama IV (Mongkut) and then served as an advisor to King Rama V
(Chulalongkorn). His mother was an offspring of the influential Bunnag family, the daughter of Thet Bunnag (later Chao Phraya Suraphan Phisut), making him a
direct descendant of Somdet Chao Phraya Borom Maha Prayurawongse.
</item 93>

<item 94>
Pierre Berton
Like his father, Pierre Berton worked in Klondike mining camps during his years as a history major at the University of British Columbia, where he also worked
on the student paper "The Ubyssey". He spent his early newspaper career in Vancouver, where at 21 he was the youngest city editor on any Canadian daily,
replacing editorial staff that had been called up during the Second World War.
</item 94>

<item 95>
Antonia the Elder
Antonia Major also known as Julia Antonia Major (Latin: Antonia Maior, "PIR" A 884) (born August/September 39 BC), also known as Antonia the Elder, was a
daughter of Triumvir Mark Antony and Octavia the Younger and a relative of the first Roman emperors of the Julio-Claudian dynasty. She was a niece of the first
emperor Augustus, step cousin of the emperor Tiberius, paternal great-aunt of the emperor Caligula, maternal aunt and great-aunt-in law of the emperor Claudius,
and paternal grandmother and maternal great-great aunt of the emperor Nero.
</item 95>

<item 96>
Qing dynasty
On 12 February 1912, after rounds of negotiations, Longyu issued an imperial edict bringing about the abdication of the child emperor Puyi. This brought an end
to over 2,000 years of Imperial China and began an extended period of instability of warlord factionalism. The unorganized political and economic systems
combined with a widespread criticism of Chinese culture led to questioning and doubt about the future. In the 1930s, the Empire of Japan invaded Northeast China
and founded Manchukuo in 1932, with Puyi, as the emperor. After the invasion by the Soviet Union, Manchukuo collapsed in 1945.
</item 96>

<item 97>
Kuroi Senji
Kuroi Senji (黒井 千次) is a pen name of Osabe Shunjirō (長部 瞬二郎, born May 28, 1932), Japanese author of fiction and essays.
</item 97>

<item 98>
Lenny Montana
Lenny Montana (born Leonardo Passafaro; March 13, 1926 -- May 12, 1992) was an American actor who played the role of feared hitman Luca Brasi in The Godfather.
Prior to becoming an actor, he had a successful career as a professional wrestler as well as an enforcer for the Colombo family.
</item 98>

<item 99>
Zhu Qinan
Zhu Qinan (; born November 15, 1984 in Wenzhou, Zhejiang) is a male Chinese sport shooter. He won the gold medal at the 2004 Athens Olympics in the Men's 10 m
Air Rifle event and a silver medal at the 2008 Beijing Olympics in the Men's 10 m Air Rifle event. Zhu currently is studying at Zhejiang University.
</item 99>

<item 100>
Muammar Gaddafi
The son of an impoverished Bedouin goat herder, Gaddafi became involved in politics while at school in Sabha, subsequently enrolling in the Royal Military
Academy, Benghazi. Founding a revolutionary cell within the military, in 1969 they seized power from the absolute monarchy of King Idris in a bloodless coup.
Becoming Chairman of the governing Revolutionary Command Council (RCC), Gaddafi abolished the monarchy and proclaimed the Republic. Ruling by decree, he
implemented measures to remove what he viewed as foreign imperialist influence from Libya, and strengthened ties to Arab nationalist governments. Intent on
pushing Libya towards "Islamic socialism", he introduced sharia as the basis for the legal system and nationalized the oil industry, using the increased
revenues to bolster the military, implement social programs and fund revolutionary militants across the world. In 1973 he initiated a "Popular Revolution" with
the formation of General People's Committees (GPCs), purported to be a system of direct democracy, but retained personal control over major decisions. He
outlined his Third International Theory that year, publishing these ideas in The Green Book.
</item 100>
=== END ITEM id=9463b2463c12d69c ===

=== ITEM id=c99c9235e48a222e ===
Gold sentences and facts:
Sentence 0: The Toyopet Master, introduced in January 1955, is a passenger car that was an update to the SF/RH model with a modernized body. As for its predecessor, it has a ladder frame with leaf sprung front and rear axles. The Toyopet Master was an evolution of an earlier Toyota sedan called the Toyota SF/RH model (also known as the Super), and was sold in parallel with the first Toyota Crown. The more conservative Master was introduced as a frugally equipped version meant for taxi usage. The Master and Crown shared the same R-series engine, which produces in the Master. It was sold at a chain of Toyota Japan dealerships called "Toyota Store", next to the more upscale Crown, which was intended as a private purchase alternative to the Master.
  Fact 0.0: The Toyopet Master was introduced in January 1955
  Fact 0.1: The Toyopet Master is a passenger car
  Fact 0.2: The Toyopet Master is an update to the SF/RH model with a modernized body
  Fact 0.3: Like its predecessor, the Toyopet Master has a ladder frame
  Fact 0.4: Like its predecessor, the Toyopet Master has leaf sprung front and rear axles
  Fact 0.5: The Toyopet Master was an evolution of an earlier Toyota sedan called the Toyota SF/RH model, also known as the Super
  Fact 0.6: The Toyopet Master was sold in parallel with the first Toyota Crown
  Fact 0.7: The Toyopet Master was introduced as a frugally equipped version meant for taxi usage
  Fact 0.8: The Toyopet Master and the Toyota Crown shared the same R-series engine
  Fact 0.9: The R-series engine produces a certain output in the Toyopet Master
  Fact 0.10: The Toyopet Master was sold at a chain of Toyota Japan dealerships called 'Toyota Store'
  Fact 0.11: The Toyota Store dealerships sold the Toyopet Master next to the more upscale Crown
  Fact 0.12: The Crown was intended as a private purchase alternative to the Master
Sentence 1: The Acura Legend is a mid-size luxury/executive car manufactured by Honda. It was sold in the U.S., Canada, and parts of China under Honda's luxury brand, Acura, from 1985 to 1995, as both a sedan, which was classified as a full-size car, and a coupe, which was classified as a mid-size car (similar to how the Honda Accord is set up today). It was the first flagship sedan sold under the Acura nameplate, until being renamed in 1996 as the Acura 3.5RL. The 3.5RL was the North American version of the KA9 series Honda Legend.
  Fact 1.0: The Acura Legend is a mid-size luxury/executive car manufactured by Honda
  Fact 1.1: The Acura Legend was sold in the U.S., Canada, and parts of China under Honda's luxury brand, Acura
  Fact 1.2: The Acura Legend was sold from 1985 to 1995
  Fact 1.3: The Acura Legend was sold as a sedan, which was classified as a full-size car
  Fact 1.4: The Acura Legend was sold as a coupe, which was classified as a mid-size car
  Fact 1.5: The coupe classification of the Acura Legend is similar to how the Honda Accord is set up today
  Fact 1.6: The Acura Legend was the first flagship sedan sold under the Acura nameplate
  Fact 1.7: The Acura Legend was renamed the Acura 3.5RL in 1996
  Fact 1.8: The Acura 3.5RL was the North American version of the KA9 series Honda Legend
Sentence 2: Some buyers lamented the small size of the first Japanese compacts, and both Toyota and Nissan (then known as Datsun) introduced larger cars such as the Toyota Corona Mark II, the Toyota Cressida, the Mazda 616 and Datsun 810, which added passenger space and amenities such as air conditioning, power steering, AM-FM radios, and even power windows and central locking without increasing the price of the vehicle. A decade after the 1973 oil crisis, Honda, Toyota and Nissan, affected by the 1981 voluntary export restraints, opened US assembly plants and established their luxury divisions (Acura, Lexus and Infiniti, respectively) to distinguish themselves from their mass-market brands.
  Fact 2.0: Some buyers lamented the small size of the first Japanese compacts
  Fact 2.1: Toyota and Nissan, then known as Datsun, introduced larger cars such as the Toyota Corona Mark II, the Toyota Cressida, the Mazda 616, and the Datsun 810
  Fact 2.2: The larger cars added passenger space and amenities such as air conditioning, power steering, AM-FM radios, and even power windows and central locking
  Fact 2.3: The larger cars added these amenities without increasing the price of the vehicle
  Fact 2.4: A decade after the 1973 oil crisis, Honda, Toyota, and Nissan were affected by the 1981 voluntary export restraints
  Fact 2.5: Honda, Toyota, and Nissan opened US assembly plants after the 1981 voluntary export restraints
  Fact 2.6: Honda, Toyota, and Nissan established luxury divisions, Acura, Lexus, and Infiniti respectively, to distinguish themselves from their mass-market brands

Retrieved items:
<item 1>
Toyota
From September 1947, Toyota's small - sized vehicles were sold under the name ``Toyopet ''(トヨペット). The first vehicle sold under this name was the Toyopet SA,
but it also included vehicles such as the Toyopet SB light truck, Toyopet Stout light truck, Toyopet Crown, Toyopet Master, and the Toyopet Corona. The word``
Toyopet (Japanese article)'' was a nickname given to the Toyota SA due to its small size, as the result of a naming contest the Toyota Company organized in
1947. However, when Toyota eventually entered the American market in 1957 with the Crown, the name was not well received due to connotations of toys and pets.
The name was soon dropped for the American market, but continued in other markets until the mid-1960s.
</item 1>

<item 2>
Toyota
By the early 1960s, the US had begun placing stiff import tariffs on certain vehicles. The so - called ``chicken tax ''of 1964 placed a 25% tax on imported
light trucks. In response to the tariff, Toyota, Nissan Motor Co. and Honda Motor Co. began building plants in the US by the early 1980s.
</item 2>

<item 3>
Toyopet Master
The Toyopet Master, introduced in January 1955, is a passenger car that was an update to the SF/RH model with a modernized body. As for its predecessor, it has
a ladder frame with leaf sprung front and rear axles. The Toyopet Master was an evolution of an earlier Toyota sedan called the Toyota SF/RH model (also known
as the Super), and was sold in parallel with the first Toyota Crown. The more conservative Master was introduced as a frugally equipped version meant for taxi
usage. The Master and Crown shared the same R-series engine, which produces in the Master. It was sold at a chain of Toyota Japan dealerships called "Toyota
Store", next to the more upscale Crown, which was intended as a private purchase alternative to the Master.
</item 3>

<item 4>
Toyopet Master
The Toyopet Master range also included the Masterline RR16 pickup, the Masterline RR17 van and the Masterline RR19 double pickup (with two rows of seats). They
were introduced in November 1955, originally only as a single-cab pickup and a van. The double pickup was added in August 1956, around which time the engine was
upgraded to provide . These replaced the SG commercial models and were the first car-based trucks to enter production in Japan. The Masterline commercial models
were carried over after the discontinuation of the Master. They were built until replaced by a new Crown-based Masterline in March 1959, for the Toyota Store
sales channel. A smaller Coronaline version was also developed to be sold through Toyopet dealers.
</item 4>

<item 5>
Acura RL
The first-generation Acura RL was a rebadged version of the third-generation Honda Legend, and was first introduced to the North American market in 1996, to
replace the second-generation Acura Legend. The second-generation Acura RL was a rebadged version of the fourth-generation Honda Legend, introduced to the North
American market in September 2004, as a 2005 model. This iteration of the RL received an extensive mid-generational facelift for the 2009 model year, and a
further update for 2011. The third-generation debuted for the 2014 model year as the Acura RLX.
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
Acura RL
The Acura RL is a mid-sized / executive luxury car that was manufactured by the Acura division of Honda for the 1996–2012 model years over two generations. The
RL was the flagship of the marque, having succeeded the Acura Legend, and was replaced in 2013 by the Acura RLX. All models of the Legend, RL and RLX lines have
been adapted from the Japanese domestic market Honda Legend. The model name "RL" is an abbreviation for "Refined Luxury."
</item 7>

<item 8>
Acura Legend
The Acura Legend is a mid-size luxury/executive car manufactured by Honda. It was sold in the U.S., Canada, and parts of China under Honda's luxury brand,
Acura, from 1985 to 1995, as both a sedan, which was classified as a full-size car, and a coupe, which was classified as a mid-size car (similar to how the
Honda Accord is set up today). It was the first flagship sedan sold under the Acura nameplate, until being renamed in 1996 as the Acura 3.5RL. The 3.5RL was the
North American version of the KA9 series Honda Legend.
</item 8>

<item 9>
Acura RLX
The Acura RLX is a full-size luxury sedan manufactured by Honda and sold under their Acura division, released in 2013. Succeeding the Acura RL, the RLX offers
two versions, a front-wheel drive base model equipped with Acura's Precision All-Wheel Steer (P-AWS) four-wheel steering system, and a hybrid variant featuring
SH-AWD that serves as Acura's flagship. The JDM version, the Honda Legend, is only offered with the SH-AWD powertrain.
</item 9>

<item 10>
Acura EL
The Acura EL is a subcompact executive car that was built at Honda's Alliston, Ontario, plant, and also the first Acura built in Canada. The EL is a
badge-engineered Honda Civic with a higher level of features.
</item 10>
=== END ITEM id=c99c9235e48a222e ===
