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

This file has 5 items.

=== ITEM id=658166849b1f961e ===
Gold sentences and facts:
Sentence 0: Archaeological discovery shows that "Nanjing Man" lived in more than 500 thousand years ago. Zun, a kind of wine vessel, was found to exist in Beiyinyangying culture of Nanjing in about 5000 years ago. In the late period of Shang dynasty, Taibo of Zhou came to Jiangnan and established Wu state, and the first stop is in Nanjing area according to some historians based on discoveries in Taowu and Hushu culture. According to legend,[which?] Fuchai, King of the State of Wu, founded a fort named Yecheng (冶城) in today's Nanjing area in 495 BC. Later in 473 BC, the State of Yue conquered Wu and constructed the fort of Yuecheng (越城) on the outskirts of the present-day Zhonghua Gate. In 333 BC, after eliminating the State of Yue, the State of Chu built Jinling Yi (金陵邑) in the western part of present-day Nanjing. It was renamed Moling (秣陵) during reign of Qin Shi Huang. Since then, the city experienced destruction and renewal many times.[citation needed] The area was successively part of Kuaiji, Zhang and Danyang prefectures in Qin and Han dynasty, and part of Yangzhou region which was established as the nation's 13 supervisory and administrative regions in the 5th year of Yuanfeng in Han dynasty (106 BC). Nanjing was later the capital city of Danyang Prefecture, and had been the capital city of Yangzhou for about 400 years from late Han to early Tang.
  Fact 0.0: Archaeological discovery shows that "Nanjing Man" lived more than 500 thousand years ago.
  Fact 0.1: Zun, a kind of wine vessel, was found to exist in the Beiyinyangying culture of Nanjing about 5000 years ago.
  Fact 0.2: In the late Shang dynasty period, Taibo of Zhou came to Jiangnan and established Wu state.
  Fact 0.3: According to some historians, based on discoveries in Taowu and Hushu culture, Taibo's first stop was in the Nanjing area.
  Fact 0.4: According to legend, Fuchai, King of the State of Wu, founded a fort named Yecheng (冶城) in today's Nanjing area in 495 BC.
  Fact 0.5: In 473 BC, the State of Yue conquered Wu and constructed the fort of Yuecheng (越城) on the outskirts of the present-day Zhonghua Gate.
  Fact 0.6: In 333 BC, after eliminating the State of Yue, the State of Chu built Jinling Yi (金陵邑) in the western part of present-day Nanjing.
  Fact 0.7: Jinling Yi was renamed Moling (秣陵) during the reign of Qin Shi Huang.
  Fact 0.8: Since then, the city has experienced destruction and renewal many times.
  Fact 0.9: The area was successively part of Kuaiji, Zhang and Danyang prefectures in the Qin and Han dynasties.
  Fact 0.10: The area was part of the Yangzhou region, which was established as one of the nation's 13 supervisory and administrative regions in the 5th year of Yuanfeng in the Han dynasty (106 BC).
  Fact 0.11: Nanjing was later the capital city of Danyang Prefecture.
  Fact 0.12: Nanjing had been the capital city of Yangzhou for about 400 years, from late Han to early Tang.
Sentence 1: Early during the Taiping Rebellion, Qing forces suffered a series of disastrous defeats culminating in the loss of the regional capital city of Nanjing in 1853. Shortly thereafter, a Taiping expeditionary force penetrated as far north as the suburbs of Tianjin, the imperial heartlands. In desperation the Qing court ordered a Chinese official, Zeng Guofan, to organize regional and village militias into an emergency army called tuanlian. Zeng Guofan's strategy was to rely on local gentry to raise a new type of military organization from those provinces that the Taiping rebels directly threatened. This new force became known as the Xiang Army, named after the Hunan region where it was raised. The Xiang Army was a hybrid of local militia and a standing army. It was given professional training, but was paid for out of regional coffers and funds its commanders — mostly members of the Chinese gentry — could muster. The Xiang Army and its successor, the Huai Army, created by Zeng Guofan's colleague and mentee Li Hongzhang, were collectively called the "Yong Ying" (Brave Camp).
  Fact 1.0: Early in the Taiping Rebellion, Qing forces suffered a series of disastrous defeats.
  Fact 1.1: The defeats culminated in the loss of the regional capital city of Nanjing in 1853.
  Fact 1.2: Shortly thereafter, a Taiping expeditionary force penetrated as far north as the suburbs of Tianjin, the imperial heartlands.
  Fact 1.3: In desperation, the Qing court ordered Chinese official Zeng Guofan to organize regional and village militias into an emergency army called tuanlian.
  Fact 1.4: Zeng Guofan's strategy was to rely on local gentry to raise a new type of military organization from the provinces directly threatened by the Taiping rebels.
  Fact 1.5: This new force became known as the Xiang Army, named after the Hunan region where it was raised.
  Fact 1.6: The Xiang Army was a hybrid of local militia and a standing army.
  Fact 1.7: The Xiang Army was given professional training.
  Fact 1.8: The Xiang Army was paid for out of regional coffers and funded by what its commanders, mostly members of the Chinese gentry, could muster.
  Fact 1.9: The Xiang Army and its successor, the Huai Army, were collectively called the "Yong Ying" (Brave Camp).
  Fact 1.10: The Huai Army was created by Zeng Guofan's colleague and mentee Li Hongzhang.
Sentence 2: Yaxing Coach (Yangzhou Yaxing Motor Coach Co., Ltd) is a bus manufacturer based in Yangzhou, Jiangsu, China. It is a subsidiary of Jiangsu Yaxing that was founded in 1998. Buses are produced under the "Yaxing", "Yangtse（Yangzlv）", and more recently Asiastar brands.
  Fact 2.0: Yaxing Coach (Yangzhou Yaxing Motor Coach Co., Ltd) is a bus manufacturer based in Yangzhou, Jiangsu, China.
  Fact 2.1: Yaxing Coach is a subsidiary of Jiangsu Yaxing.
  Fact 2.2: Jiangsu Yaxing was founded in 1998.
  Fact 2.3: Yaxing Coach produces buses under the "Yaxing", "Yangtse（Yangzlv）", and more recently Asiastar brands.

Retrieved items:
<item 1>
Sino-Tibetan relations during the Ming dynasty
During his travels beginning in 1403, Deshin Shekpa was induced by further exhortations by the Ming court to visit Nanjing by April 10, 1407. Norbu writes that
the Yongle Emperor, following the tradition of Mongol emperors and their reverence for the Sakya lamas, showed an enormous amount of deference towards Deshin
Shekpa. The Yongle Emperor came out of the palace in Nanjing to greet the Karmapa and did not require him to kowtow like a tributary vassal. According to Karma
Thinley, the emperor gave the Karmapa the place of honor at his left, and on a higher throne than his own. Rossabi and others describe a similar arrangement
made by Kublai Khan and the Sakya Phagpa lama, writing that Kublai would "sit on a lower platform than the Tibetan cleric" when receiving religious instructions
from him.
</item 1>

<item 2>
Qing dynasty
In the wake of these external defeats, the Guangxu Emperor initiated the Hundred Days' Reform of 1898. Newer, more radical advisers such as Kang Youwei were
given positions of influence. The emperor issued a series of edicts and plans were made to reorganize the bureaucracy, restructure the school system, and
appoint new officials. Opposition from the bureaucracy was immediate and intense. Although she had been involved in the initial reforms, the empress dowager
stepped in to call them off, arrested and executed several reformers, and took over day-to-day control of policy. Yet many of the plans stayed in place, and the
goals of reform were implanted.
</item 2>

<item 3>
Sino-Tibetan relations during the Ming dynasty
In his usurpation of the throne from the Jianwen Emperor (r. 1398–1402), the Yongle Emperor was aided by the Buddhist monk Yao Guangxiao, and like his father,
the Hongwu Emperor, the Yongle Emperor was "well-disposed towards Buddhism", claims Rossabi. On March 10, 1403, the Yongle Emperor invited Deshin Shekpa, 5th
Karmapa Lama (1384–1415), to his court, even though the fourth Karmapa had rejected the invitation of the Hongwu Emperor. A Tibetan translation in the 16th
century preserves the letter of the Yongle Emperor, which the Association for Asian Studies notes is polite and complimentary towards the Karmapa. The letter of
invitation reads,
</item 3>

<item 4>
Zhejiang
The Song dynasty reëstablished unity around 960. Under the Song, the prosperity of South China began to overtake that of North China. After the north was lost
to the Jurchen Jin dynasty in 1127 following the Jingkang Incident, Hangzhou became the capital of the Southern Song under the name Lin'an. Renowned for its
prosperity and beauty, it may have been the largest city in the world at the time. From then on, north Zhejiang and neighboring south Jiangsu have been
synonymous with luxury and opulence in Chinese culture. The Mongol conquest and the establishment of the Yuan dynasty in 1279 ended Hangzhou's political clout,
but its economy continued to prosper. Marco Polo visited the city, which he called "Kinsay" (after the Chinese Jingshi, meaning "Capital City") claiming it was
"the finest and noblest city in the world".
</item 4>

<item 5>
Nanjing
Archaeological discovery shows that "Nanjing Man" lived in more than 500 thousand years ago. Zun, a kind of wine vessel, was found to exist in Beiyinyangying
culture of Nanjing in about 5000 years ago. In the late period of Shang dynasty, Taibo of Zhou came to Jiangnan and established Wu state, and the first stop is
in Nanjing area according to some historians based on discoveries in Taowu and Hushu culture. According to legend,[which?] Fuchai, King of the State of Wu,
founded a fort named Yecheng (冶城) in today's Nanjing area in 495 BC. Later in 473 BC, the State of Yue conquered Wu and constructed the fort of Yuecheng (越城) on
the outskirts of the present-day Zhonghua Gate. In 333 BC, after eliminating the State of Yue, the State of Chu built Jinling Yi (金陵邑) in the western part of
present-day Nanjing. It was renamed Moling (秣陵) during reign of Qin Shi Huang. Since then, the city experienced destruction and renewal many times.
</item 5>

<item 6>
Gongbo
Gongbo (, died 845 BC) was the third ruler of the ancient Chinese state of Qin, founded when his grandfather Feizi was granted a small fief at Qin by King Xiao
of Zhou. Gongbo succeeded his father, the Marquis of Qin, who died in 848 BC, and ruled for three years. He died in 845 BC and was succeeded by his son Qin
Zhong.
</item 6>

<item 7>
Qing dynasty
On 12 February 1912, after rounds of negotiations, Longyu issued an imperial edict bringing about the abdication of the child emperor Puyi. This brought an end
to over 2,000 years of Imperial China and began an extended period of instability of warlord factionalism. The unorganized political and economic systems
combined with a widespread criticism of Chinese culture led to questioning and doubt about the future. In the 1930s, the Empire of Japan invaded Northeast China
and founded Manchukuo in 1932, with Puyi, as the emperor. After the invasion by the Soviet Union, Manchukuo collapsed in 1945.
</item 7>

<item 8>
Sino-Tibetan relations during the Ming dynasty
The exact nature of relations between Tibet and the Ming dynasty of China (1368–1644) is unclear. Analysis of the relationship is further complicated by modern
political conflicts and the application of Westphalian sovereignty to a time when the concept did not exist. Some Mainland Chinese scholars, such as Wang Jiawei
and Nyima Gyaincain, assert that the Ming dynasty had unquestioned sovereignty over Tibet, pointing to the Ming court's issuing of various titles to Tibetan
leaders, Tibetans' full acceptance of these titles, and a renewal process for successors of these titles that involved traveling to the Ming capital. Scholars
within China also argue that Tibet has been an integral part of China since the 13th century and that it was thus a part of the Ming Empire. But most scholars
outside China, such as Turrell V. Wylie, Melvin C. Goldstein, and Helmut Hoffman, say that the relationship was one of suzerainty, that Ming titles were only
nominal, that Tibet remained an independent region outside Ming control, and that it simply paid tribute until the Jiajing Emperor (1521–1566), who ceased
relations with Tibet.
</item 8>

<item 9>
Nanjing
As the center of the empire, early-Ming Nanjing had worldwide connections. It was home of the admiral Zheng He, who went to sail the Pacific and Indian Oceans,
and it was visited by foreign dignitaries, such as a king from Borneo (Boni 渤泥), who died during his visit to China in 1408. The Tomb of the King of Boni, with
a spirit way and a tortoise stele, was discovered in Yuhuatai District (south of the walled city) in 1958, and has been restored.
</item 9>

<item 10>
Sino-Tibetan relations during the Ming dynasty
In order to seek out the Karmapa, the Yongle Emperor dispatched his eunuch Hou Xian and the Buddhist monk Zhi Guang (d. 1435) to Tibet. Traveling to Lhasa
either through Qinghai or via the Silk Road to Khotan, Hou Xian and Zhi Guang did not return to Nanjing until 1407.
</item 10>

<item 11>
Sino-Tibetan relations during the Ming dynasty
Some scholars note that Tibetan leaders during the Ming frequently engaged in civil war and conducted their own foreign diplomacy with neighboring states such
as Nepal. Some scholars underscore the commercial aspect of the Ming-Tibetan relationship, noting the Ming dynasty's shortage of horses for warfare and thus the
importance of the horse trade with Tibet. Others argue that the significant religious nature of the relationship of the Ming court with Tibetan lamas is
underrepresented in modern scholarship. In hopes of reviving the unique relationship of the earlier Mongol leader Kublai Khan (r. 1260–1294) and his spiritual
superior Drogön Chögyal Phagpa (1235–1280) of the Sakya school of Tibetan Buddhism, the Yongle Emperor (r. 1402–1424) made a concerted effort to build a secular
and religious alliance with Deshin Shekpa (1384–1415), the Karmapa of the Karma Kagyu school. However, the Yongle Emperor's attempts were unsuccessful.
</item 11>

<item 12>
Sino-Tibetan relations during the Ming dynasty
A. Tom Grunfeld says that Tsongkhapa claimed ill health in his refusal to appear at the Ming court, while Rossabi adds that Tsongkhapa cited the "length and
arduousness of the journey" to China as another reason not to make an appearance. This first request by the Ming was made in 1407, but the Ming court sent
another embassy in 1413, this one led by the eunuch Hou Xian (候顯; fl. 1403–1427), which was again refused by Tsongkhapa. Rossabi writes that Tsongkhapa did not
want to entirely alienate the Ming court, so he sent his disciple Chosrje Shākya Yeshes to Nanjing in 1414 on his behalf, and upon his arrival in 1415 the
Yongle Emperor bestowed upon him the title of "State Teacher"—the same title earlier awarded the Phagmodrupa ruler of Tibet. The Xuande Emperor (r.
</item 12>

<item 13>
Qing dynasty
Han Chinese Banners were made up of Han Chinese who defected to the Qing up to 1644 and joined the Eight Banners, giving them social and legal privileges in
addition to being acculturated to Manchu culture. So many Han defected to the Qing and swelled the ranks of the Eight Banners that ethnic Manchus became a
minority, making up only 16% in 1648, with Han Bannermen dominating at 75% and Mongol Bannermen making up the rest. This multi-ethnic force in which Manchus
were only a minority conquered China for the Qing.
</item 13>

<item 14>
Nanjing
The first emperor of the Ming dynasty, Zhu Yuanzhang (the Hongwu Emperor), who overthrew the Yuan dynasty, renamed the city Yingtian, rebuilt it, and made it
the dynastic capital in 1368. He constructed a 48 km (30 mi) long city wall around Yingtian, as well as a new Ming Palace complex, and government halls. It took
200,000 laborers 21 years to finish the project. The present-day City Wall of Nanjing was mainly built during that time and today it remains in good condition
and has been well preserved. It is among the longest surviving city walls in China. The Jianwen Emperor ruled from 1398 to 1402.
</item 14>

<item 15>
Princess Pingyi
It is not known when she was born to Yuan Dan (元亶) the Prince of Qinghe, a grandson of Emperor Xiaowen, but what is known is that during the reign of Emperor
Xiaowu (532-535), she was created the Princess Pingyi. In 534, Emperor Xiaowu, seeking to escape the grasp of Gao Huan, fled west from the capital Luoyang to
the domain of the independent general Yuwen Tai. Gao Huan subsequently made her brother Yuan Shanjian emperor (as Emperor Xiaojing), signifying a division of
Northern Wei into Eastern Wei (with Emperor Xiaojing as emperor) and Western Wei (with Emperor Xiaowu as emperor). She was subsequently given to Gao Huan's son
Gao Cheng as his wife, although the date of the marriage is not known.
</item 15>

<item 16>
Hundred Days' Reform
The Hundred Days' Reform was a failed 104 - day national, cultural, political, and educational reform movement from 11 June to 22 September 1898 in late Qing
dynasty China. It was undertaken by the young Guangxu Emperor and his reform - minded supporters. Following the issuing of the reformative edicts, a coup d'état
(``The Coup of 1898 '', Wuxu Coup) was perpetrated by powerful conservative opponents led by Empress Dowager Cixi.
</item 16>

<item 17>
Nanjing
Nanjing has a number of other names, and some historical names are now used as names of districts of the city, and among them there is the name Jiangning (江寧),
whose former character Jiang (江, River) is the former part of the name Jiangsu and latter character Ning (寧, simplified form 宁, Peace) is the short name of
Nanjing. When being the capital of a state, for instance, ROC, Jing (京) is adopted as the abbreviation of Nanjing. Although as a city located in southern part
of China becoming Chinese national capital as early as in Jin dynasty, the name Nanjing was designated to the city in Ming dynasty, about a thousand years
later. Nanjing is particularly known as Jinling (金陵, literally meaning Gold Mountain) and the old name has been used since the Warring States Period in Zhou
Dynasty.
</item 17>

<item 18>
Nanjing
Over two centuries after the removal of the capital to Beijing, Nanjing was destined to become the capital of a Ming emperor one more time. After the fall of
Beijing to Li Zicheng's rebel forces and then to the Manchu-led Qing dynasty in the spring of 1644, the Ming prince Zhu Yousong was enthroned in Nanjing in June
1644 as the Hongguang Emperor. His short reign was described by later historians as the first reign of the so-called Southern Ming dynasty.
</item 18>

<item 19>
Qing dynasty
Early during the Taiping Rebellion, Qing forces suffered a series of disastrous defeats culminating in the loss of the regional capital city of Nanjing in 1853.
Shortly thereafter, a Taiping expeditionary force penetrated as far north as the suburbs of Tianjin, the imperial heartlands. In desperation the Qing court
ordered a Chinese official, Zeng Guofan, to organize regional and village militias into an emergency army called tuanlian. Zeng Guofan's strategy was to rely on
local gentry to raise a new type of military organization from those provinces that the Taiping rebels directly threatened. This new force became known as the
Xiang Army, named after the Hunan region where it was raised. The Xiang Army was a hybrid of local militia and a standing army. It was given professional
training, but was paid for out of regional coffers and funds its commanders — mostly members of the Chinese gentry — could muster. The Xiang Army and its
successor, the Huai Army, created by Zeng Guofan's colleague and mentee Li Hongzhang, were collectively called the "Yong Ying" (Brave Camp).
</item 19>

<item 20>
Qing dynasty
Yet controlling the "Mandate of Heaven" was a daunting task. The vastness of China's territory meant that there were only enough banner troops to garrison key
cities forming the backbone of a defense network that relied heavily on surrendered Ming soldiers. In addition, three surrendered Ming generals were singled out
for their contributions to the establishment of the Qing dynasty, ennobled as feudal princes (藩王), and given governorships over vast territories in Southern
China. The chief of these was Wu Sangui, who was given the provinces of Yunnan and Guizhou, while generals Shang Kexi and Geng Jingzhong were given Guangdong
and Fujian provinces respectively.
</item 20>

<item 21>
Sino-Tibetan relations during the Ming dynasty
According to Chen, the Ming officer of Hezhou (modern day Linxia) informed the Hongwu Emperor that the general situation in Dbus and Gtsang "was under control,"
and so he suggested to the emperor that he offer the second Phagmodru ruler, Jamyang Shakya Gyaltsen, an official title. According to the Records of the
Founding Emperor, the Hongwu Emperor issued an edict granting the title "Initiation State Master" to Sagya Gyaincain, while the latter sent envoys to the Ming
court to hand over his jade seal of authority along with tribute of colored silk and satin, statues of the Buddha, Buddhist scriptures, and sarira.
</item 21>

<item 22>
Nanjing
A monument to the huge human cost of some of the gigantic construction projects of the early Ming dynasty is the Yangshan Quarry (located some 15–20 km (9–12
mi) east of the walled city and Ming Xiaoling mausoleum), where a gigantic stele, cut on the orders of the Yongle Emperor, lies abandoned, just as it was left
600 years ago when it was understood it was impossible to move or complete it.
</item 22>

<item 23>
History of the Ming dynasty
After lying dormant and dilapidated for decades, the Grand Canal was restored under the Yongle Emperor's rule from 1411 -- 1415. The impetus for restoring the
canal was to solve the perennial problem of shipping grain north to Beijing. Shipping the annual 4,000,000 shi (one shi is equal to 107 liters) was made
difficult with an inefficient system of shipping grain through the East China Sea or by several different inland canals that necessitated the transferring of
grain onto several different barge types in the process, including shallow and deep - water barges. William Atwell quotes Ming dynasty sources that state the
amount of collected tax grain was actually 30 million shi (93 million bushels), much larger than what Brook notes. The Yongle Emperor commissioned some 165,000
workers to dredge the canal bed in western Shandong and built a series of fifteen canal locks. The reopening of the Grand Canal had implications for Nanjing as
well, as it was surpassed by the well - positioned city of Suzhou as the paramount commercial center of China.
</item 23>

<item 24>
Yinchuan Hedong International Airport
Yinchuan Hedong International Airport is the primary airport serving Yinchuan, the capital of Ningxia Hui Autonomous Region, People's Republic of China. It is
located southeast of downtown Yinchuan in the town of Linghe of Lingwu City. A relatively small airport compared to many airports in China, it nevertheless is
the autonomous region's main aviation gateway. Its name "Hedong" literally means "East of the River" and derives from the airport's location east of the Yellow
River. It is connected to over 20 cities by either direct flights, or transferring in Xi'an and Beijing. The terminal building covers a total area of . In 2013,
the airport handled 4,247,843 passengers, making it the 39th-busiest airport in China.
</item 24>

<item 25>
York, Upper Canada
The Town of York was the second capital of the district of Upper Canada and the predecessor to Toronto (1834). It was established in 1793 by Lieutenant -
Governor John Graves Simcoe as a ``temporary ''location for the capital of Upper Canada, while he made plans to build a capital near today's London, Ontario.
Simcoe renamed the location York after Prince Frederick, Duke of York and Albany, George III's second son. Simcoe gave up his plan to build a capital at London,
and York became the permanent capital of Upper Canada on February 1, 1796. That year Simcoe returned to Britain and was temporarily replaced by Peter Russell.
</item 25>

<item 26>
Nanjing
Both the Qing viceroy and the Taiping king resided in buildings that would later be known as the Presidential Palace. When Qing forces led by Zeng Guofan retook
the city in 1864, a massive slaughter occurred in the city with over 100,000 estimated to have committed suicide or fought to the death. Since the Taiping
Rebellion began, Qing forces allowed no rebels speaking its dialect to surrender. This policy of mass murder of civilians occurred in Nanjing.
</item 26>

<item 27>
Sino-Tibetan relations during the Ming dynasty
Chen Qingying, Professor of History and Director of the History Studies Institute under the China Tibetology Research Center in Beijing, writes that the Ming
court conferred new official positions on ex-Yuan Tibetan leaders of the Phachu Kargyu and granted them lower-ranking positions. Of the county (zong or dzong)
leaders of Neiwo Zong and Renbam Zong, Chen states that when "the Emperor learned the actual situation of the Phachu Kargyu, the Ming court then appointed the
main Zong leaders to be senior officers of the Senior Command of Dbus and Gtsang." The official posts that the Ming court established in Tibet, such as senior
and junior commanders, offices of Qianhu (in charge of 1,000 households), and offices of Wanhu (in charge of 10,000 households), were all hereditary positions
according to Chen, but he asserts that "the succession of some important posts still had to be approved by the emperor," while old imperial mandates had to be
returned to the Ming court for renewal.
</item 27>

<item 28>
Consort Chen Farong
Emperor Ming died in 472, and was succeeded by his son Liu Yu (Emperor Houfei). Because Liu Zhun, as the emperor's brother, carried the title of Prince of
Ancheng, Consort Chen was honored as the Princess Dowager of Ancheng. After the impulsive and violent Emperor Houfei was assassinated in 477, the general Xiao
Daocheng effectively took over the government and made Liu Zhun a puppet emperor. Consort Chen, as the emperor's mother, was honored as "Consort Dowager" (皇太妃)
but not as empress dowager—that title belonged to Emperor Ming's wife Empress Wang. Xiao forced Emperor Shun to yield the throne to him in 479, ending Liu Song
and starting Southern Qi, and Emperor Shun was created the Prince of Ruyin. Accordingly, Consort Chen became known as the Princess Dowager of Ruyin. Later that
year, the former Emperor Shun was killed by soldiers who were supposed to protect him, and Xiao then ordered a general killing of the Liu clan. It appeared
unlikely that Consort Chen would have been killed in the slaughter, although it is not known when she died.
</item 28>

<item 29>
Sino-Tibetan relations during the Ming dynasty
During the reign of the Jiajing Emperor (r. 1521–1567), the native Chinese ideology of Daoism was fully sponsored at the Ming court, while Tibetan Vajrayana and
even Chinese Buddhism were ignored or suppressed. Even the History of Ming states that the Tibetan lamas discontinued their trips to Ming China and its court at
this point. Grand Secretary Yang Tinghe under Jiajing was determined to break the eunuch influence at court which typified the Zhengde era, an example being the
costly escort of the eunuch Liu Yun as described above in his failed mission to Tibet. The court eunuchs were in favor of expanding and building new commercial
ties with foreign countries such as Portugal, which Zhengde deemed permissible since he had an affinity for foreign and exotic people.
</item 29>

<item 30>
Modern history
The Qing dynasty (1644–1911) was founded after the fall of the Ming, the last Han Chinese dynasty, by the Manchus. The Manchus were formerly known as the
Jurchens. When Beijing was captured by Li Zicheng's peasant rebels in 1644, the Chongzhen Emperor, the last Ming emperor, committed suicide. The Manchus then
allied with former Ming general Wu Sangui and seized control of Beijing, which became the new capital of the Qing dynasty. The Mancus adopted the Confucian
norms of traditional Chinese government in their rule of China proper. Schoppa, the editor of The Columbia Guide to Modern Chinese History argues, "A date
around 1780 as the beginning of modern China is thus closer to what we know today as historical 'reality'. It also allows us to have a better baseline to
understand the precipitous decline of the Chinese polity in the nineteenth and twentieth centuries."
</item 30>

<item 31>
Qin Zhong
Qin Zhong or Zhong of Qin (, died 822 BC) was the fourth ruler of the state of Qin (r. 844 to 822 BC) during China's Zhou dynasty. Qin at the time was a small
fief that had been granted to his great-grandfather Feizi for his work breeding horses for King Xiao of Zhou. Qin Zhong succeeded his father Gongbo, who died in
845 BC. Their ancestral name was Ying ().
</item 31>

<item 32>
Qing dynasty
The formal structure of the Qing government centered on the Emperor as the absolute ruler, who presided over six Boards (Ministries[c]), each headed by two
presidents[d] and assisted by four vice presidents.[e] In contrast to the Ming system, however, Qing ethnic policy dictated that appointments were split between
Manchu noblemen and Han officials who had passed the highest levels of the state examinations. The Grand Secretariat,[f] which had been an important
policy-making body under the Ming, lost its importance during the Qing and evolved into an imperial chancery. The institutions which had been inherited from the
Ming formed the core of the Qing "Outer Court," which handled routine matters and was located in the southern part of the Forbidden City.
</item 32>

<item 33>
Heian period
Following Kammu's death in 806 and a succession struggle among his sons, two new offices were established in an effort to adjust the Taika-Taihō administrative
structure. Through the new Emperor's Private Office, the emperor could issue administrative edicts more directly and with more self-assurance than before. The
new Metropolitan Police Board replaced the largely ceremonial imperial guard units. While these two offices strengthened the emperor's position temporarily,
soon they and other Chinese-style structures were bypassed in the developing state. In 838 the end of the imperial-sanctioned missions to Tang China, which had
begun in 630, marked the effective end of Chinese influence. Tang China was in a state of decline, and Chinese Buddhists were severely persecuted, undermining
Japanese respect for Chinese institutions. Japan began to turn inward.
</item 33>

<item 34>
Modern history
In 1912, the Republic of China was established and Sun Yat-sen was inaugurated in Nanjing as the first Provisional President. But power in Beijing already had
passed to Yuan Shikai, who had effective control of the Beiyang Army, the most powerful military force in China at the time. To prevent civil war and possible
foreign intervention from undermining the infant republic, leaders agreed to Army's demand that China be united under a Beijing government. On March 10, in
Beijing, Shikai was sworn in as the second Provisional President of the Republic of China.
</item 34>

<item 35>
Nanjing
Zhu Yousong, however, fared a lot worse than his ancestor Zhu Yuanzhang three centuries earlier. Beset by factional conflicts, his regime could not offer
effective resistance to Qing forces, when the Qing army, led by the Manchu prince Dodo approached Jiangnan the next spring. Days after Yangzhou fell to the
Manchus in late May 1645, the Hongguang Emperor fled Nanjing, and the imperial Ming Palace was looted by local residents. On June 6, Dodo's troops approached
Nanjing, and the commander of the city's garrison, Zhao the Earl of Xincheng, promptly surrendered the city to them. The Manchus soon ordered all male residents
of the city to shave their heads in the Manchu queue way. They requisitioned a large section of the city for the bannermen's cantonment, and destroyed the
former imperial Ming Palace, but otherwise the city was spared the mass murders and destruction that befell Yangzhou.
</item 35>

<item 36>
Zhang Yaoling
Zhang Yaoling was the oldest son of his father Zhang Chonghua (Duke Jinglie) and therefore was designated his heir apparent. When Zhang Chonghua died in 353, he
succeeded Zhang Chonghua as the ruler of Former Liang (with the title Duke of Xiping), but actual power was in the hands of his uncle, Zhang Zuo the Marquess of
Changning. In early 354, Zhang Zuo, who had carried on an affair with Zhang Chonghua's mother Princess Dowager Ma, gained her support to take over as ruler, and
Zhang Yaoling was demoted to the title of Marquess of Liangning.
</item 36>

<item 37>
Nanjing
Nanjing, with a total land area of 6,598 square kilometres (2,548 sq mi), is situated in the heartland of drainage area of lower reaches of Yangtze River, and
in Yangtze River Delta, one of the largest economic zones of China. The Yangtze River flows past the west side and then north side of Nanjing City, while the
Ningzheng Ridge surrounds the north, east and south side of the city. The city is 300 kilometres (190 mi) west-northwest of Shanghai, 1,200 kilometres (750 mi)
south-southeast of Beijing, and 1,400 kilometres (870 mi) east-northeast of Chongqing. The downstream Yangtze River flows from Jiujiang, Jiangxi, through Anhui
and Jiangsu to East Sea, north to drainage basin of downstream Yangtze is Huai River basin and south to it is Zhe River basin, and they are connected by the
Grand Canal east to Nanjing.
</item 37>

<item 38>
Sino-Tibetan relations during the Ming dynasty
Despite this glowing message by the Emperor, Chan writes that a year later in 1446, the Ming court cut off all relations with the Karmapa hierarchs. Until then,
the court was unaware that Deshin Shekpa had died in 1415. The Ming court had believed that the representatives of the Karma Kagyu who continued to visit the
Ming capital were sent by the Karmapa.
</item 38>

<item 39>
Consort Yujiulü
Consort Yujiulü (郁久閭椒房, personal name unknown) (died 452), formally Empress Gong (恭皇后, literally "the respectful empress"), was a consort of Tuoba Huang (Crown
Prince Jingmu), a crown prince of the Chinese/Xianbei dynasty Northern Wei. She was the mother of Emperor Wencheng.
</item 39>

<item 40>
Emperor Yuan of Liang
Emperor Yuan of Liang () (16 September 508 – 27 January 555), personal name Xiao Yi (蕭繹), courtesy name Shicheng (世誠), nickname Qifu (七符), was an emperor of the
Chinese Liang Dynasty. After his father Emperor Wu and brother Emperor Jianwen were successively taken hostage and controlled by the rebel general Hou Jing,
Xiao Yi was largely viewed as the "de facto" leader of Liang, and after defeating Hou in 552 declared himself emperor. In 554, after offending Yuwen Tai, the
paramount general of rival Western Wei, Western Wei forces descended on and captured his capital Jiangling (江陵, in modern Jingzhou, Hubei), executing him and
instead declaring his nephew Xiao Cha (Emperor Xuan) the Emperor of Liang.
</item 40>

<item 41>
Sino-Tibetan relations during the Ming dynasty
Throughout the following month, the Yongle Emperor and his court showered the Karmapa with presents. At Linggu Temple in Nanjing, he presided over the religious
ceremonies for the Yongle Emperor's deceased parents, while twenty-two days of his stay were marked by religious miracles that were recorded in five languages
on a gigantic scroll that bore the Emperor's seal. During his stay in Nanjing, Deshin Shekpa was bestowed the title "Great Treasure Prince of Dharma" by the
Yongle Emperor. Elliot Sperling asserts that the Yongle Emperor, in bestowing Deshin Shekpa with the title of "King" and praising his mystical abilities and
miracles, was trying to build an alliance with the Karmapa as the Mongols had with the Sakya lamas, but Deshin Shekpa rejected the Yongle Emperor's offer. In
fact, this was the same title that Kublai Khan had offered the Sakya Phagpa lama, but Deshin Shekpa persuaded the Yongle Emperor to grant the title to religious
leaders of other Tibetan Buddhist sects.
</item 41>

<item 42>
Nanjing
Nanjing ( listen; Chinese: 南京, "Southern Capital") is the city situated in the heartland of lower Yangtze River region in China, which has long been a major
centre of culture, education, research, politics, economy, transport networks and tourism. It is the capital city of Jiangsu province of People's Republic of
China and the second largest city in East China, with a total population of 8,216,100, and legally the capital of Republic of China which lost the mainland
during the civil war. The city whose name means "Southern Capital" has a prominent place in Chinese history and culture, having served as the capitals of
various Chinese dynasties, kingdoms and republican governments dating from the 3rd century AD to 1949. Prior to the advent of pinyin romanization, Nanjing's
city name was spelled as Nanking or Nankin.
</item 42>

<item 43>
History of Beijing
The city of Beijing has a long and rich history that dates back over 3,000 years. Prior to the unification of China by the First Emperor in 221 BC, Beijing had
been for centuries the capital of the ancient states of Ji and Yan. During the first millennia of imperial rule, Beijing was a provincial city in northern
China. Its stature grew in the 10th to the 13th centuries when the nomadic Khitan and forest - dwelling Jurchen peoples from beyond the Great Wall expanded
southward and made the city a capital of their dynasties, the Liao and Jin. When Kublai Khan made Dadu the capital of the Mongol - led Yuan dynasty (1279 --
1368), all of China was ruled from Beijing for the first time.
</item 43>

<item 44>
Tang dynasty
Zhu Wen, originally a salt smuggler who had served under the rebel Huang Chao, surrendered to Tang forces. By helping to defeat Huang, he was renamed Zhu
Quanzhong and granted a series of rapid military promotions to military governor of Xuanwu Circuit. Zhu later conquered many circuits and became the most
powerful warlord. In 903 he controlled the imperial court and forced Emperor Zhaozong of Tang moved the capital to Luoyang, preparing to take the throne
himself. In 904 Zhu assassinated Emperor Zhaozong to replace him with the emperor's young son Emperor Ai of Tang. In 905 Zhu executed 9 brothers of Emperor Ai
as well as many officials and Empress Dowager He. In 907 the Tang dynasty was ended when Zhu deposed the Emperor Ai and took the throne for himself (known
posthumously as Emperor Taizu of Later Liang). He established the Later Liang, which inaugurated the Five Dynasties and Ten Kingdoms period. A year later Zhu
had the deposed Emperor Ai poisoned to death.
</item 44>

<item 45>
History of Beijing
From 1279 onward, with the exception of two interludes from 1368 to 1420 and 1928 to 1949, Beijing would remain as China's capital, serving as the seat of power
for the Ming dynasty (1421 -- 1644), the Manchu - led Qing dynasty (1644 -- 1912), the early Republic of China (1912 -- 1928) and now the People's Republic of
China (1949 -- present).
</item 45>

<item 46>
Nanjing
Since then, the city experienced destruction and renewal many times.[citation needed] The area was successively part of Kuaiji, Zhang and Danyang prefectures in
Qin and Han dynasty, and part of Yangzhou region which was established as the nation's 13 supervisory and administrative regions in the 5th year of Yuanfeng in
Han dynasty (106 BC). Nanjing was later the capital city of Danyang Prefecture, and had been the capital city of Yangzhou for about 400 years from late Han to
early Tang.
</item 46>

<item 47>
Yaxing Coach
Yaxing Coach (Yangzhou Yaxing Motor Coach Co., Ltd) is a bus manufacturer based in Yangzhou, Jiangsu, China. It is a subsidiary of Jiangsu Yaxing that was
founded in 1998. Buses are produced under the "Yaxing", "Yangtse（Yangzlv）", and more recently Asiastar brands.
</item 47>

<item 48>
Sino-Tibetan relations during the Ming dynasty
The Ming dynasty granted titles to lamas of schools such as the Karmapa Kargyu, but the latter had previously declined Mongol invitations to receive titles.
When the Ming Yongle Emperor invited Je Tsongkhapa (1357–1419), founder of the Gelug school, to come to the Ming court and pay tribute, the latter declined.
Wang and Nyima write that this was due to old age and physical weakness, and also because of efforts being made to build three major monasteries. Chen Qingying
states that Tsongkhapa wrote a letter to decline the Emperor's invitation, and in this reply, Tsongkhapa wrote:
</item 48>

<item 49>
Nanjing
The Xinhai Revolution led to the founding of the Republic of China in January 1912 with Sun Yat-sen as the first provisional president and Nanking was selected
as its new capital. However, the Qing Empire controlled large regions to the north, so revolutionaries asked Yuan Shikai to replace Sun as president in exchange
for the abdication of Puyi, the Last Emperor. Yuan demanded the capital be Beijing (closer to his power base).
</item 49>

<item 50>
Sino-Tibetan relations during the Ming dynasty
The Xuande Emperor (r. 1425–1435) even granted this disciple Chosrje Shākya Yeshes the title of a "King" (王). This title does not appear to have held any
practical meaning, or to have given its holder any power, at Tsongkhapa's Ganden Monastery. Wylie notes that this—like the Karma Kargyu—cannot be seen as a
reappointment of Mongol Yuan offices, since the Gelug school was created after the fall of the Yuan dynasty.
</item 50>
=== END ITEM id=658166849b1f961e ===

=== ITEM id=db50a2460b223dbf ===
Gold sentences and facts:
Sentence 0: East German literature is the literature produced in East Germany from the time of the Soviet occupation in 1945 until the end of the communist government in 1990. The literature of this period was heavily influenced by the concepts of socialist realism and controlled by the communist government. As a result, the literature of the German Democratic Republic (East Germany) was for decades dismissed as nothing more than "Boy meet Tractor literature", but its study is now considered a legitimate field. Because of its language, the literature is more accessible to western scholars and is considered to be one of the most reliable, if not the most reliable, sources about East Germany.
  Fact 0.0: East German literature is the literature produced in East Germany from the time of the Soviet occupation in 1945 until the end of the communist government in 1990.
  Fact 0.1: East German literature was heavily influenced by the concepts of socialist realism.
  Fact 0.2: East German literature was controlled by the communist government.
  Fact 0.3: East German literature was for decades dismissed as nothing more than 'Boy meet Tractor literature'.
  Fact 0.4: The study of East German literature is now considered a legitimate field.
  Fact 0.5: Because of its language, East German literature is more accessible to western scholars.
  Fact 0.6: East German literature is considered one of the most reliable, if not the most reliable, sources about East Germany.
Sentence 1: Andreas Zülow (born 23 October 1965 in Ludwigslust) is a retired amateur boxer from East Germany who won a Lightweight gold medal at the 1988 Summer Olympic Games. He also won the Silver medal at the 1989 World Amateur Boxing Championships in Moscow, and the Bronze medal at the 1986 World Amateur Boxing Championships in Reno.
  Fact 1.0: Andreas Zülow was born on 23 October 1965 in Ludwigslust.
  Fact 1.1: Andreas Zülow is a retired amateur boxer from East Germany.
  Fact 1.2: Andreas Zülow won a Lightweight gold medal at the 1988 Summer Olympic Games.
  Fact 1.3: Andreas Zülow won the silver medal at the 1989 World Amateur Boxing Championships in Moscow.
  Fact 1.4: Andreas Zülow won the bronze medal at the 1986 World Amateur Boxing Championships in Reno.
Sentence 2: Heinz-Josef Große was a 34-year-old East German (GDR) construction worker who was shot and killed on 29 March 1982 by GDR border guards on the Inner German border at Schifflersgrund, near Bad Sooden-Allendorf.
  Fact 2.0: Heinz-Josef Große was a 34-year-old East German (GDR) construction worker.
  Fact 2.1: Heinz-Josef Große was shot and killed on 29 March 1982 by GDR border guards.
  Fact 2.2: Heinz-Josef Große was shot on the Inner German border at Schifflersgrund, near Bad Sooden-Allendorf.

Retrieved items:
<item 1>
History of Germany (1945–1990)
The Cold War divided Germany between the Allies in the west and Soviets in the east. Germans had little voice in government until 1949 when two states emerged:
</item 1>

<item 2>
Heinz-Josef Große
Heinz-Josef Große was a 34-year-old East German (GDR) construction worker who was shot and killed on 29 March 1982 by GDR border guards on the Inner German
border at Schifflersgrund, near Bad Sooden-Allendorf.
</item 2>

<item 3>
Andreas Zülow
Andreas Zülow (born 23 October 1965 in Ludwigslust) is a retired amateur boxer from East Germany who won a Lightweight gold medal at the 1988 Summer Olympic
Games. He also won the Silver medal at the 1989 World Amateur Boxing Championships in Moscow, and the Bronze medal at the 1986 World Amateur Boxing
Championships in Reno.
</item 3>

<item 4>
East Prussia
After the expulsion of the German population ethnic Russians, Belarusians, and Ukrainians were settled in the northern part. In the Soviet part of the region, a
policy of eliminating all remnants of German history was pursued. All German place names were replaced by new Russian names. The exclave was a military zone,
which was closed to foreigners; Soviet citizens could only enter with special permission. In 1967 the remnants of Königsberg Castle were demolished on the
orders of Leonid Brezhnev to make way for a new "House of the Soviets".
</item 4>

<item 5>
Richard Grelling
Richard Grelling was born in Berlin, at that time the capital of Prussia. He studied law but after finishing his studies worked as a writer and dramatist.
</item 5>

<item 6>
Transportpolizei
After German reunification in 1990 the "Transportpolizei" was dissolved, with some 1200 of its personnel transferring to the (West) German "Bahnpolizei". On
April 1, 1992 the "Bahnpolizei" was taken over by the German Federal Border Guard (now called the German Federal Police).
</item 6>

<item 7>
East Germany–West Germany football rivalry
On national team level West Germany played its first post-war international on 22 November 1950 against Switzerland in Stuttgart, while East Germany played
their first game against Poland on 21 September 1952 in Warsaw and its 293rd and last on 12 September 1990 against Belgium in Brussels. The two sides met just
once on senior national team level, on 22 June 1974, in a group game of the 1974 FIFA World Cup, held in West Germany. The game in Hamburg, in front of 62,000,
was won 1 -- 0 by the guest team courtesy to a goal by Jürgen Sparwasser. East Germany finished the tournament in sixth place while West Germany won the FIFA
World Cup. For the East it was the only participation while the West won the 1954 and 1990 editions as well. The two countries never met again at this level
despite West Germany frequently requesting a rematch but the East declining, despite strong interest from East German players, coaches and fans.
</item 7>

<item 8>
Literature of East Germany
East German literature is the literature produced in East Germany from the time of the Soviet occupation in 1945 until the end of the communist government in
1990. The literature of this period was heavily influenced by the concepts of socialist realism and controlled by the communist government. As a result, the
literature of the German Democratic Republic (East Germany) was for decades dismissed as nothing more than "Boy meet Tractor literature", but its study is now
considered a legitimate field. Because of its language, the literature is more accessible to western scholars and is considered to be one of the most reliable,
if not the most reliable, sources about East Germany.
</item 8>

<item 9>
Iron Curtain
The Iron Curtain took physical shape in the form of border defenses between the countries of western and eastern Europe. These were some of the most heavily
militarised areas in the world, particularly the so - called ``inner German border ''-- commonly known as die Grenze in German -- between East and West Germany.
The inner German border was marked in rural areas by double fences made of steel mesh (expanded metal) with sharp edges, while near urban areas a high concrete
barrier similar to the Berlin Wall was built. The installation of the Wall in 1961 brought an end to a decade during which the divided capital of divided
Germany was one of the easiest places to move west across the Iron Curtain.
</item 9>

<item 10>
East Germany–West Germany football rivalry
With the German reunification a special game between the two former countries was planned for 21 November 1990 in Leipzig but was cancelled after a fatal
shooting of a supporter at a game between FC Sachsen Leipzig and FC Berlin by the police on 3 November. West and East Germany had been drawn against each other
for the qualifying of the 1992 UEFA European Football Championship but the latter was withdrawn because of the German reunification.
</item 10>
=== END ITEM id=db50a2460b223dbf ===

=== ITEM id=c11dadaca8381bd8 ===
Gold sentences and facts:
Sentence 0: Morris Mike Medavoy (born January 21, 1941) is an American film producer and executive, co-founder of Orion Pictures (1978), former chairman of TriStar Pictures, former head of production for United Artists (1974–1978) and current chairman and CEO of Phoenix Pictures.
  Fact 0.0: Morris Mike Medavoy was born January 21, 1941.
  Fact 0.1: Morris Mike Medavoy is an American film producer and executive.
  Fact 0.2: Morris Mike Medavoy is a co-founder of Orion Pictures (1978).
  Fact 0.3: Morris Mike Medavoy is a former chairman of TriStar Pictures.
  Fact 0.4: Morris Mike Medavoy is a former head of production for United Artists (1974–1978).
  Fact 0.5: Morris Mike Medavoy is the current chairman and CEO of Phoenix Pictures.
Sentence 1: Yankovic and Levey wrote the film after Yankovic's second studio album, looking to apply the musician's parody and comedy to film, and chose the approach of George being a straight man with a vivid imagination to support the inclusion of parodies within the film. They struggled with finding a film production company for financing the film, but were eventually able to get Orion Pictures' support after stating they could keep the film costs under $5 million. Principal filming took place around Tulsa, Oklahoma, with many of the extras for the film from the Tulsa and Dallas, Texas areas.
  Fact 1.0: Yankovic and Levey wrote the film after Yankovic's second studio album.
  Fact 1.1: Yankovic and Levey wanted to apply the musician's parody and comedy to film.
  Fact 1.2: Yankovic and Levey chose the approach of George being a straight man with a vivid imagination.
  Fact 1.3: This approach supported the inclusion of parodies within the film.
  Fact 1.4: Yankovic and Levey struggled with finding a film production company for financing the film.
  Fact 1.5: Yankovic and Levey were eventually able to get Orion Pictures' support after stating they could keep the film costs under $5 million.
  Fact 1.6: Principal filming took place around Tulsa, Oklahoma.
  Fact 1.7: Many of the extras for the film came from the Tulsa and Dallas, Texas areas.

Retrieved items:
<item 1>
Mickey Mouse
This claim, however, has been debunked by Disney historian Jim Korkis, since at the time of Mickey Mouse's development, Disney Studios had been located on
Hyperion Avenue for several years, and Walt Disney never kept an office or other working space at Warner Brothers, having no professional relationship with
Warner Brothers, as the Alice Comedies and Oswald cartoons were distributed by Universal.
</item 1>

<item 2>
Paul Allen
Allen and his sister Jody Allen together were the owners and executive producers of Vulcan Productions, a television and film production company headquartered
in Seattle within the entertainment division of Vulcan Inc. Their films have received various recognition, ranging from a Peabody to Independent Spirit Awards,
Grammys and Emmys. In 2014 alone, Allen's film, "We The Economy," won 12 awards including a Webby award for best Online News & Politics Series. The films have
also been nominated for Golden Globes and Academy Awards among many others. Vulcan Productions' films and documentary projects include "Far from Heaven" (2002),
"Hard Candy" (2005), "Rx for Survival: A Global Health Challenge" (2005), "Where God Left His Shoes" (2006), "" (2007), "This Emotional Life" (2010), "We The
Economy" (2014) "Racing Extinction" (2015) and Oscar-nominated "Body Team 12" (2015).
</item 2>

<item 3>
Hallmark Movies & Mysteries
Hallmark Movies & Mysteries Launched January 20, 2004; 14 years ago (2004 - 01 - 20) Owned by Crown Media Holdings Picture format 1080i (HDTV) (HD feed
downgraded to letterboxed 480i for SDTVs) Country United States Language English Broadcast area Nationwide Headquarters Studio City, Los Angeles, California
Formerly called Hallmark Movie Channel (2004 -- 2014) Sister channel (s) Hallmark Channel Hallmark Drama Website Official website Availability Satellite DirecTV
565 (HD) Dish Network 187 (HD / SD) 9444 (HD) Cable Available on many cable systems check local listings IPTV Verizon FiOS 739 (HD) 239 (SD) AT&T U-verse 1366
(HD) 366 (SD) Sling TV Internet Protocol television PlayStation Vue Internet Protocol television
</item 3>

<item 4>
Elevating Entertainment Motion Pictures
Founded in 2007 by Grammy nominated, Dove Award winning artist, producer and filmmaker Dave Moody and his son Joshua Moody, the company is focused on producing,
distributing and marketing family-friendly, uplifting, and life-inspiring motion picture entertainment.
</item 4>

<item 5>
The Man from U.N.C.L.E.
Originally, co-creator Sam Rolfe wanted to leave the meaning of U.N.C.L.E. ambiguous so it could refer to either ``Uncle Sam ''or the United Nations. Concerns
by Metro - Goldwyn - Mayer's (MGM) legal department about using`` U.N.'' for commercial purposes resulted in the producers' clarification that U.N.C.L.E. was an
acronym for the United Network Command for Law and Enforcement. Each episode had an ``acknowledgement ''to the U.N.C.L.E. in the end titles.
</item 5>

<item 6>
Amblimation
Amblimation was the animation production arm of Steven Spielberg's Amblin Entertainment. It only made three films: "" (1991), "We're Back! A Dinosaur's Story"
(1993) and "Balto" (1995), which were all distributed by Universal Pictures. The studio was shut down in 1997 and some of the Amblimation staff went on to join
DreamWorks Animation, which was later acquired in 2016, by Universal's parent company NBCUniversal for $3.8 billion, making it Universal's third animation unit
following Universal Animation Studios and Illumination. The company's mascot, Fievel Mousekewitz ("An American Tail"), appears in its production logo. A project
to adapt the 1981 Andrew Lloyd Webber musical "Cats" was in the making, but was abandoned with the studio's closure.
</item 6>

<item 7>
Videodrome
Videodrome is a 1983 Canadian science fiction body horror film written and directed by David Cronenberg and starring James Woods, Sonja Smits, and Deborah
Harry. Set in Toronto during the early 1980s, it follows the CEO of a small UHF television station who stumbles upon a broadcast signal featuring extreme
violence and torture. The layers of deception and mind-control conspiracy unfold as he uncovers the signal's source, and loses touch with reality in a series of
increasingly bizarre and violent organic hallucinations.
</item 7>

<item 8>
Veoh
Veoh is an Internet television company based in San Diego, California. It allows users to find and watch major studio content, independent productions and
user-generated material. The company is a subsidiary of Israeli start-up Qlipso.
</item 8>

<item 9>
Universal Pictures
Universal owned the rights to the "Oswald the Lucky Rabbit" character, although Walt Disney and Ub Iwerks had created Oswald, and their films had enjoyed a
successful theatrical run. After Charles Mintz had unsuccessfully demanded that Disney accept a lower fee for producing the property, Mintz produced the films
with his own group of animators. Instead, Disney and Iwerks created Mickey Mouse who in 1928 stared in the first "sync" sound animated short, Steamboat Willie.
This moment effectively launched Walt Disney Studios' foothold, while Universal became a minor player in film animation. Universal subsequently severed its link
to Mintz and formed its own in-house animation studio to produce Oswald cartoons headed by Walter Lantz.
</item 9>

<item 10>
The Cracker Factory
The Cracker Factory is an American television movie directed by Burt Brinckerhoff. The teleplay by Richard Shapiro is based on the best-selling 1977 novel by
Joyce Rebeta-Burditt. The film was broadcast by ABC on March 16, 1979.
</item 10>

<item 11>
Warner Records
Warner Bros. Records Parent company Warner Music Group Founded March 19, 1958; 60 years ago (1958 - 03 - 19) Founder James Conkling Distributor (s) Self -
distributed (In the US) WEA International (Outside the US) Rhino Entertainment Company (Re-issues) Genre Various Country of origin United States Location
Burbank, California, U.S. Official website warnerbrosrecords.com
</item 11>

<item 12>
Tundra Publishing
Tundra Publishing was a Northampton, Massachusetts-based comic book publisher founded by Kevin Eastman in 1990. The company was founded to provide a venue for
adventurous, creator-owned work by talented cartoonists and illustrators. Its publications were noted in the trade for their high production values, including
glossy paper stock, full-color printing, and square binding. Tundra was one of the earlier creator-owned companies, before the formation of Image Comics and
Dark Horse Comics' Legends imprint.
</item 12>

<item 13>
Howard the Duck (film)
Howard the Duck is a 1986 American comic science fiction film directed by Willard Huyck and starring Lea Thompson, Jeffrey Jones, and Tim Robbins. Based on the
Marvel comic book of the same title, the film was produced by Gloria Katz and written by Huyck and Katz, with George Lucas as executive producer. The screenplay
was originally intended to be an animated film, but the film adaptation became live-action because of a contractual obligation. Although several TV adaptations
of Marvel characters had aired during the preceding 21 years, this was the first theatrically released feature film, coming after the serial Captain America.
</item 13>

<item 14>
Unisys
Unisys was formed in 1986 through the merger of mainframe corporations Sperry and Burroughs, with Burroughs buying Sperry for $4.8 billion. The name was chosen
from over 31,000 submissions in an internal competition when Christian L Machen submitted the word "Unisys" which was composed of parts of the words "united",
"information" and "systems".
</item 14>

<item 15>
UHF (film)
Yankovic and Levey wrote the film after Yankovic's second studio album, looking to apply the musician's parody and comedy to film, and chose the approach of
George being a straight man with a vivid imagination to support the inclusion of parodies within the film. They struggled with finding a film production company
for financing the film, but were eventually able to get Orion Pictures' support after stating they could keep the film costs under $5 million. Principal filming
took place around Tulsa, Oklahoma, with many of the extras for the film from the Tulsa and Dallas, Texas areas.
</item 15>

<item 16>
American Bandstand
"American Bandstand" premiered locally in late March 1950 as Bandstand on Philadelphia television station WFIL-TV Channel 6 (now WPVI-TV), as a replacement for
a weekday movie that had shown predominantly British films. Hosted by Bob Horn as a television adjunct to his radio show of the same name on WFIL radio,
"Bandstand" mainly featured short musical films produced by Snader Telescriptions and Official Films, with occasional studio guests. This incarnation was an
early predecessor of sorts of the music video shows that became popular in the 1980s, featuring films that are themselves the ancestors of music videos.
</item 16>

<item 17>
The Cube (film)
The Cube is an hour-long teleplay that aired on NBC's weekly anthology television show "NBC Experiment in Television" in 1969. The production was produced and
directed by puppeteer and filmmaker Jim Henson, and was one of several experiments with the live-action film medium which he conducted in the 1960s, before
focusing entirely on "The Muppets" and other puppet works. The screenplay was co-written by long-time Muppet writer Jerry Juhl.
</item 17>

<item 18>
Dark Castle Entertainment
Dark Castle Entertainment is an American film production label and a division of Silver Pictures, a production house formerly affiliated with Warner Bros. It
was formed in 1999 by Joel Silver, Robert Zemeckis, and Gilbert Adler. Susan Downey was the Vice President of Development until February 2009, a term running
congruent to her tenure as a VP of Production at parent company Silver Pictures.
</item 18>

<item 19>
Amblin Entertainment
Amblin Entertainment is an American film production company founded by director and producer Steven Spielberg, and film producers Kathleen Kennedy and Frank
Marshall in 1981. The company's headquarters are located on the backlot of Universal Studios in Universal City, California. The company distributes all of the
films from Amblin Partners under the Amblin Entertainment name.
</item 19>

<item 20>
The Right Stuff Records
The Right Stuff Records is a reissue record label that was part of EMI, which is now owned by Universal Music Group and is based out of Santa Monica,
California.
</item 20>
=== END ITEM id=c11dadaca8381bd8 ===

=== ITEM id=f3d6c62f4398dc84 ===
Gold sentences and facts:
Sentence 0: Today the boundaries of the Ukrainian language to the Russian language are still not drawn clearly, with an intermediate dialect between them, called Surzhyk, developing in Ukraine.
  Fact 0.0: The boundaries of the Ukrainian language to the Russian language are still not drawn clearly today.
  Fact 0.1: An intermediate dialect between Ukrainian and Russian, called Surzhyk, is developing in Ukraine.
Sentence 1: In mid-November The Shevchenko Ukrainian Language Society was officially registered. On November 19, 1989, a public gathering in Kiev attracted thousands of mourners, friends and family to the reburial in Ukraine of three inmates of the infamous Gulag Camp No. 36 in Perm in the Ural Mountains: human-rights activists Vasyl Stus, Oleksiy Tykhy, and Yuriy Lytvyn. Their remains were reinterred in Baikove Cemetery. On November 26, 1989, a day of prayer and fasting was proclaimed by Cardinal Myroslav Lubachivsky, thousands of faithful in western Ukraine participated in religious services on the eve of a meeting between Pope John Paul II and Soviet President Gorbachev. On November 28, 1989, the Ukrainian SSR's Council for Religious Affairs issued a decree allowing Ukrainian Catholic congregations to register as legal organizations. The decree was proclaimed on December 1, coinciding with a meeting at the Vatican between the pope and the Soviet president.
  Fact 1.0: In mid-November, The Shevchenko Ukrainian Language Society was officially registered.
  Fact 1.1: On November 19, 1989, a public gathering in Kiev attracted thousands of mourners, friends and family.
  Fact 1.2: The November 19, 1989 gathering was for the reburial in Ukraine of three inmates of Gulag Camp No. 36 in Perm in the Ural Mountains.
  Fact 1.3: The three reburied inmates were human-rights activists Vasyl Stus, Oleksiy Tykhy, and Yuriy Lytvyn.
  Fact 1.4: Gulag Camp No. 36 in Perm was infamous.
  Fact 1.5: The remains of the three reburied inmates were reinterred in Baikove Cemetery.
  Fact 1.6: On November 26, 1989, a day of prayer and fasting was proclaimed by Cardinal Myroslav Lubachivsky.
  Fact 1.7: Thousands of faithful in western Ukraine participated in religious services on the eve of a meeting between Pope John Paul II and Soviet President Gorbachev.
  Fact 1.8: On November 28, 1989, the Ukrainian SSR's Council for Religious Affairs issued a decree allowing Ukrainian Catholic congregations to register as legal organizations.
  Fact 1.9: The decree was proclaimed on December 1.
  Fact 1.10: The proclamation of the decree coincided with a meeting at the Vatican between the pope and the Soviet president.
Sentence 2: In late February, large public rallies took place in Kiev to protest the election laws, on the eve of the March 26 elections to the USSR Congress of People's Deputies, and to call for the resignation of the first secretary of the Communist Party of Ukraine, Volodymyr Scherbytsky, lampooned as "the mastodon of stagnation." The demonstrations coincided with a visit to Ukraine by Soviet President Gorbachev. On February 26, 1989, between 20,000 and 30,000 people participated in an unsanctioned ecumenical memorial service in Lviv, marking the anniversary of the death of 19th Century Ukrainian artist and nationalist Taras Shevchenko.
  Fact 2.0: In late February, large public rallies took place in Kiev to protest the election laws.
  Fact 2.1: The late February rallies took place on the eve of the March 26 elections to the USSR Congress of People's Deputies.
  Fact 2.2: The late February rallies called for the resignation of Volodymyr Scherbytsky, first secretary of the Communist Party of Ukraine.
  Fact 2.3: Volodymyr Scherbytsky was lampooned as 'the mastodon of stagnation.'
  Fact 2.4: The demonstrations coincided with a visit to Ukraine by Soviet President Gorbachev.
  Fact 2.5: On February 26, 1989, between 20,000 and 30,000 people participated in an unsanctioned ecumenical memorial service in Lviv.
  Fact 2.6: The February 26, 1989 Lviv service marked the anniversary of the death of 19th Century Ukrainian artist and nationalist Taras Shevchenko.

Retrieved items:
<item 1>
Dissolution of the Soviet Union
On the night of December 25, 1991, at 7:32 p.m. Moscow time, after Gorbachev left the Kremlin, the Soviet flag was lowered for the last time, and the Russian
tricolor was raised in its place, symbolically marking the end of the Soviet Union. The next day, December 26, 1991, the Council of Republics, the upper chamber
of the Union's Supreme Soviet, issued a formal Declaration recognizing that the Soviet Union had ceased to exist as a state and subject of international law,
and voted both itself and the Soviet Union out of existence (the other chamber of the Supreme Soviet, the Council of the Union, had been unable to work since
December 12, 1991, when the recall of the Russian deputies left it without a quorum). The following day Yeltsin moved into Gorbachev's former office, though the
Russian authorities had taken over the suite two days earlier. By December 31, 1991, the few remaining Soviet institutions that had not been taken over by
Russia ceased operation, and individual republics assumed the central government's role.
</item 1>

<item 2>
Slavko Šurdonja
Slavko Šurdonja (1 October 1912 in Sušak – 8 January 1943 in Belgrade) was a Croatian, Yugoslav international, football player.
</item 2>

<item 3>
Dialect
Today the boundaries of the Ukrainian language to the Russian language are still not drawn clearly, with an intermediate dialect between them, called Surzhyk,
developing in Ukraine.
</item 3>

<item 4>
Russian Soviet Federative Socialist Republic
The Russian SFSR was controlled by the Communist Party of the Soviet Union, until the abortive 1991 August coup, which prompted President Yeltsin to suspend the
recently created Communist Party of the Russian Soviet Federative Socialist Republic.
</item 4>

<item 5>
Dissolution of the Soviet Union
In mid-November The Shevchenko Ukrainian Language Society was officially registered. On November 19, 1989, a public gathering in Kiev attracted thousands of
mourners, friends and family to the reburial in Ukraine of three inmates of the infamous Gulag Camp No. 36 in Perm in the Ural Mountains: human-rights activists
Vasyl Stus, Oleksiy Tykhy, and Yuriy Lytvyn. Their remains were reinterred in Baikove Cemetery. On November 26, 1989, a day of prayer and fasting was proclaimed
by Cardinal Myroslav Lubachivsky, thousands of faithful in western Ukraine participated in religious services on the eve of a meeting between Pope John Paul II
and Soviet President Gorbachev. On November 28, 1989, the Ukrainian SSR's Council for Religious Affairs issued a decree allowing Ukrainian Catholic
congregations to register as legal organizations. The decree was proclaimed on December 1, coinciding with a meeting at the Vatican between the pope and the
Soviet president.
</item 5>

<item 6>
Oleg Petrovich Orlov
Oleg Petrovich Orlov (born April 4, 1953 in Moscow) is a biologist, participator in post-soviet human rights movements in Russia, chairman of the Board of Human
Rights Center “Memorial,” executive board member of the Center's International, Historic-Educational Society. From 2004-2006 was in the President of the Russian
Federation's council for the development of civil society and human rights institutions. Laureate of the “For Freedom of Thought” award, given in honor of
Andrei Sakharov (2009). Member of the federal political council movement “Solidarity.”
</item 6>

<item 7>
Dissolution of the Soviet Union
In late February, large public rallies took place in Kiev to protest the election laws, on the eve of the March 26 elections to the USSR Congress of People's
Deputies, and to call for the resignation of the first secretary of the Communist Party of Ukraine, Volodymyr Scherbytsky, lampooned as "the mastodon of
stagnation." The demonstrations coincided with a visit to Ukraine by Soviet President Gorbachev. On February 26, 1989, between 20,000 and 30,000 people
participated in an unsanctioned ecumenical memorial service in Lviv, marking the anniversary of the death of 19th Century Ukrainian artist and nationalist Taras
Shevchenko.
</item 7>

<item 8>
Yakov Chubin
Yakov Chubin also known as Yakov Shub (Mstsislaw, Mogilyov Governorate, 1893 – Moscow, November 1956) served as the seventh General Secretary of the Communist
Party of the Turkmen SSR.
</item 8>

<item 9>
Dissolution of the Soviet Union
On September 30, 1989, thousands of Belorussians, denouncing local leaders, marched through Minsk to demand additional cleanup of the 1986 Chernobyl disaster
site in Ukraine. Up to 15,000 protesters wearing armbands bearing radioactivity symbols and carrying the banned red-and-white Belorussian national flag filed
through torrential rain in defiance of a ban by local authorities. Later, they gathered in the city center near the government's headquarters, where speakers
demanded resignation of Yefrem Sokolov, the republic's Communist Party leader, and called for the evacuation of half a million people from the contaminated
zones.
</item 9>

<item 10>
Russian language
Russian (ру́сский язы́к, russkiy yazyk, pronounced [ˈruskʲɪj jɪˈzɨk] ( listen)) is an East Slavic language and an official language in Russia, Belarus,
Kazakhstan, Kyrgyzstan and many minor or unrecognised territories. It is an unofficial but widely-spoken language in Ukraine, Latvia, Estonia, and to a lesser
extent, the other countries that were once constituent republics of the Soviet Union and former participants of the Eastern Bloc. Russian belongs to the family
of Indo-European languages and is one of the three living members of the East Slavic languages. Written examples of Old East Slavonic are attested from the 10th
century onwards.
</item 10>
=== END ITEM id=f3d6c62f4398dc84 ===

=== ITEM id=de08fb99e4419fb1 ===
Gold sentences and facts:
Sentence 0: In 2015 the National Gallery of Art loaned the "Small Cowper Madonna" to the Worcester Art Museum in Massachusetts (U.S.) to be exhibited alongside "The Virgin and Child (The Northbrook Madonna)". The Northbrook Madonna is in the Worcester Art Museum's permanent collection and was once attributed to Raphael. One hope of the exhibition was to identify the Master of the Northbrook Madonna.
  Fact 0.0: In 2015 the National Gallery of Art loaned the "Small Cowper Madonna" to the Worcester Art Museum in Massachusetts (U.S.).
  Fact 0.1: The Small Cowper Madonna was loaned to be exhibited alongside "The Virgin and Child (The Northbrook Madonna)".
  Fact 0.2: The Northbrook Madonna is in the Worcester Art Museum's permanent collection.
  Fact 0.3: The Northbrook Madonna was once attributed to Raphael.
  Fact 0.4: One hope of the 2015 exhibition was to identify the Master of the Northbrook Madonna.
Sentence 1: The National Gallery of Art, and its attached Sculpture Garden, is a national art museum in Washington, D.C., located on the National Mall, between 3rd and 9th Streets, at Constitution Avenue NW. Open to the public and free of charge, the museum was privately established in 1937 for the American people by a joint resolution of the United States Congress. Andrew W. Mellon donated a substantial art collection and funds for construction. The core collection includes major works of art donated by Paul Mellon, Ailsa Mellon Bruce, Lessing J. Rosenwald, Samuel Henry Kress, Rush Harrison Kress, Peter Arrell Browne Widener, Joseph E. Widener, and Chester Dale. The Gallery's collection of paintings, drawings, prints, photographs, sculpture, medals, and decorative arts traces the development of Western Art from the Middle Ages to the present, including the only painting by Leonardo da Vinci in the Americas and the largest mobile created by Alexander Calder.
  Fact 1.0: The National Gallery of Art, and its attached Sculpture Garden, is a national art museum in Washington, D.C.
  Fact 1.1: The National Gallery of Art is located on the National Mall, between 3rd and 9th Streets, at Constitution Avenue NW.
  Fact 1.2: The National Gallery of Art is open to the public and free of charge.
  Fact 1.3: The National Gallery of Art was privately established in 1937 for the American people.
  Fact 1.4: The National Gallery of Art was established by a joint resolution of the United States Congress.
  Fact 1.5: Andrew W. Mellon donated a substantial art collection to the National Gallery of Art.
  Fact 1.6: Andrew W. Mellon donated funds for construction of the National Gallery of Art.
  Fact 1.7: The core collection of the National Gallery of Art includes major works donated by Paul Mellon, Ailsa Mellon Bruce, Lessing J. Rosenwald, Samuel Henry Kress, Rush Harrison Kress, Peter Arrell Browne Widener, Joseph E. Widener, and Chester Dale.
  Fact 1.8: The Gallery's collection of paintings, drawings, prints, photographs, sculpture, medals, and decorative arts traces the development of Western Art from the Middle Ages to the present.
  Fact 1.9: The National Gallery of Art has the only painting by Leonardo da Vinci in the Americas.
  Fact 1.10: The National Gallery of Art has the largest mobile created by Alexander Calder.

Retrieved items:
<item 1>
Ansidei Madonna
Both the main painting, ""Ansidei Madonna"", and the predella ""Saint John the Baptist Preaching"", are located at the National Gallery in London.
</item 1>

<item 2>
Venus with a Mirror
Venus with a Mirror (about 1555) is a painting by Titian, now in the National Gallery of Art in Washington, DC, and it is considered to be one of the
collection's highlights.
</item 2>

<item 3>
Bartolini Salimbeni Annunciation
The Bartolini Salimbeni Annunciation (Italian: "Annunciazione Bartolini Salimbeni") is a painting by the Italian Gothic painter Lorenzo Monaco, completed just
before his death (1420–1424) and housed in the Bartolini Salimbeni Chapel of the church of Santa Trinita, Florence, Italy.
</item 3>

<item 4>
Balbi Holy Conversation
Balbi Holy Conversation (, also known as Titian Madonna and Child with Sts Catherine and Dominic and a Donor) is an oil painting by the Italian late Renaissance
painter Titian, dated to around 1513, and now held at the Fondazione Magnani-Rocca in Traversetolo, near Parma, northern Italy.
</item 4>

<item 5>
Malchiostro Annunciation
Malchiostro Annunciation is a painting by the Italian Renaissance artist Titian, completed around 1520, and housed in the Cathedral of Treviso, northern Italy.
</item 5>

<item 6>
Small Cowper Madonna
In 2015 the National Gallery of Art loaned the "Small Cowper Madonna" to the Worcester Art Museum in Massachusetts (U.S.) to be exhibited alongside "The Virgin
and Child (The Northbrook Madonna)". The Northbrook Madonna is in the Worcester Art Museum's permanent collection and was once attributed to Raphael. One hope
of the exhibition was to identify the Master of the Northbrook Madonna.
</item 6>

<item 7>
Triptych of the Annunciation
Triptych of the Annunciation is a 1483 triptych by the Flemish artist known only as the Master of the Legend of Saint Ursula, located in the Indianapolis Museum
of Art, which is in Indianapolis, Indiana. It depicts the Annunciation on the central panel, while the surrounding panels and the outside of the wings are
covered in various pairs of male saints.
</item 7>

<item 8>
Annunciation of Cortona
The Annunciation of Cortona is a panel-painting altarpiece or retable by Fra Angelico: once housed in the Church of Gesù of Cortona, it is now held at the Museo
Diocesano in Cortona.
</item 8>

<item 9>
Madonna of the Small Trees
The Madonna of the Small Trees (Italian: "Madonna degli Alberetti") is an oil on panel painting by Italian Renaissance artist Giovanni Bellini, executed in
1487. It is housed in the Gallerie dell'Accademia in Venice.
</item 9>

<item 10>
Santa Maria in Porto Altarpiece
The Santa Maria in Porto Altarpiece is a painting by the Italian Renaissance painter Ercole de' Roberti, executed in 1479-1481 and housed in the Pinacoteca di
Brera, Milan, northern Italy.
</item 10>
=== END ITEM id=de08fb99e4419fb1 ===
