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

This file has 1 items.

=== ITEM id=da865d6ca087d640 ===
Gold sentences and facts:
Sentence 0: Guangling District () is one of three districts of Yangzhou, Jiangsu province, China. The district includes the eastern half of Yangzhou's main urban area (including Yangzhou's historic center within the former city wall), and the city's eastern suburbs. The other half of the city's main urban area is in Hanjiang District.
  Fact 0.0: Guangling District is one of three districts of Yangzhou, Jiangsu province, China.
  Fact 0.1: Guangling District includes the eastern half of Yangzhou's main urban area.
  Fact 0.2: Guangling District includes Yangzhou's historic center within the former city wall.
  Fact 0.3: Guangling District includes the city's eastern suburbs.
  Fact 0.4: The other half of the city's main urban area is in Hanjiang District.
Sentence 1: Pfrang Association (also known as Pfrang) is a charitable organization based in Nanjing, China which raises money to assist with the education of children in the poor and rural regions of Jiangsu Province. Its aim is to help overcome social inequality and as a result break the cycle of lack of education, poverty, and crime.
  Fact 1.0: Pfrang Association, also known as Pfrang, is a charitable organization based in Nanjing, China.
  Fact 1.1: Pfrang Association raises money to assist with the education of children in the poor and rural regions of Jiangsu Province.
  Fact 1.2: Pfrang Association's aim is to help overcome social inequality.
  Fact 1.3: Pfrang Association's aim is to break the cycle of lack of education, poverty, and crime.
Sentence 2: Archaeological discovery shows that "Nanjing Man" lived in more than 500 thousand years ago. Zun, a kind of wine vessel, was found to exist in Beiyinyangying culture of Nanjing in about 5000 years ago. In the late period of Shang dynasty, Taibo of Zhou came to Jiangnan and established Wu state, and the first stop is in Nanjing area according to some historians based on discoveries in Taowu and Hushu culture. According to legend,[which?] Fuchai, King of the State of Wu, founded a fort named Yecheng (冶城) in today's Nanjing area in 495 BC. Later in 473 BC, the State of Yue conquered Wu and constructed the fort of Yuecheng (越城) on the outskirts of the present-day Zhonghua Gate. In 333 BC, after eliminating the State of Yue, the State of Chu built Jinling Yi (金陵邑) in the western part of present-day Nanjing. It was renamed Moling (秣陵) during reign of Qin Shi Huang. Since then, the city experienced destruction and renewal many times.[citation needed] The area was successively part of Kuaiji, Zhang and Danyang prefectures in Qin and Han dynasty, and part of Yangzhou region which was established as the nation's 13 supervisory and administrative regions in the 5th year of Yuanfeng in Han dynasty (106 BC). Nanjing was later the capital city of Danyang Prefecture, and had been the capital city of Yangzhou for about 400 years from late Han to early Tang.
  Fact 2.0: Archaeological discovery shows that 'Nanjing Man' lived more than 500 thousand years ago.
  Fact 2.1: Zun, a kind of wine vessel, was found to exist in the Beiyinyangying culture of Nanjing about 5000 years ago.
  Fact 2.2: In the late Shang dynasty, Taibo of Zhou came to Jiangnan and established Wu state.
  Fact 2.3: According to some historians, the first stop of Taibo was in the Nanjing area, based on discoveries in Taowu and Hushu culture.
  Fact 2.4: According to legend, Fuchai, King of the State of Wu, founded a fort named Yecheng in today's Nanjing area in 495 BC.
  Fact 2.5: In 473 BC, the State of Yue conquered Wu.
  Fact 2.6: The State of Yue constructed the fort of Yuecheng on the outskirts of the present-day Zhonghua Gate.
  Fact 2.7: In 333 BC, after eliminating the State of Yue, the State of Chu built Jinling Yi in the western part of present-day Nanjing.
  Fact 2.8: Jinling Yi was renamed Moling during the reign of Qin Shi Huang.
  Fact 2.9: The city experienced destruction and renewal many times since then.
  Fact 2.10: The area was successively part of Kuaiji, Zhang and Danyang prefectures in the Qin and Han dynasties.
  Fact 2.11: The area was part of the Yangzhou region, which was established as one of the nation's 13 supervisory and administrative regions in the 5th year of Yuanfeng in the Han dynasty (106 BC).
  Fact 2.12: Nanjing was later the capital city of Danyang Prefecture.
  Fact 2.13: Nanjing had been the capital city of Yangzhou for about 400 years, from late Han to early Tang.

Retrieved items:
<item 1>
Nanjing
Nanjing has a number of other names, and some historical names are now used as names of districts of the city, and among them there is the name Jiangning (江寧),
whose former character Jiang (江, River) is the former part of the name Jiangsu and latter character Ning (寧, simplified form 宁, Peace) is the short name of
Nanjing. When being the capital of a state, for instance, ROC, Jing (京) is adopted as the abbreviation of Nanjing. Although as a city located in southern part
of China becoming Chinese national capital as early as in Jin dynasty, the name Nanjing was designated to the city in Ming dynasty, about a thousand years
later. Nanjing is particularly known as Jinling (金陵, literally meaning Gold Mountain) and the old name has been used since the Warring States Period in Zhou
Dynasty.
</item 1>

<item 2>
Isenburg-Arnfels
Isenburg-Arnfels was the name of a state of the Holy Roman Empire, located in the Bad Hönningen area in modern Rhineland-Palatinate, Germany.
</item 2>

<item 3>
Gongbo
Gongbo (, died 845 BC) was the third ruler of the ancient Chinese state of Qin, founded when his grandfather Feizi was granted a small fief at Qin by King Xiao
of Zhou. Gongbo succeeded his father, the Marquis of Qin, who died in 848 BC, and ruled for three years. He died in 845 BC and was succeeded by his son Qin
Zhong.
</item 3>

<item 4>
Paris
Aside from the 20th century addition of the Bois de Boulogne, Bois de Vincennes and Paris heliport, Paris' administrative limits have remained unchanged since
1860. The Seine département had been governing Paris and its suburbs since its creation in 1790, but the rising suburban population had made it difficult to
govern as a unique entity. This problem was 'resolved' when its parent "District de la région parisienne" (Paris region) was reorganised into several new
departments from 1968: Paris became a department in itself, and the administration of its suburbs was divided between the three departments surrounding it. The
Paris region was renamed "Île-de-France" in 1977, but the "Paris region" name is still commonly used today. Paris was reunited with its suburbs on January 1,
2016 when the Métropole du Grand Paris came into existence.
</item 4>

<item 5>
Sino-Tibetan relations during the Ming dynasty
The Information Office of the State Council of the PRC preserves an edict of the Zhengtong Emperor (r. 1435–1449) addressed to the Karmapa in 1445, written
after the latter's agent had brought holy relics to the Ming court. Zhengtong had the following message delivered to the Great Treasure Prince of Dharma, the
Karmapa:
</item 5>

<item 6>
Sino-Tibetan relations during the Ming dynasty
The exact nature of relations between Tibet and the Ming dynasty of China (1368–1644) is unclear. Analysis of the relationship is further complicated by modern
political conflicts and the application of Westphalian sovereignty to a time when the concept did not exist. Some Mainland Chinese scholars, such as Wang Jiawei
and Nyima Gyaincain, assert that the Ming dynasty had unquestioned sovereignty over Tibet, pointing to the Ming court's issuing of various titles to Tibetan
leaders, Tibetans' full acceptance of these titles, and a renewal process for successors of these titles that involved traveling to the Ming capital. Scholars
within China also argue that Tibet has been an integral part of China since the 13th century and that it was thus a part of the Ming Empire. But most scholars
outside China, such as Turrell V. Wylie, Melvin C. Goldstein, and Helmut Hoffman, say that the relationship was one of suzerainty, that Ming titles were only
nominal, that Tibet remained an independent region outside Ming control, and that it simply paid tribute until the Jiajing Emperor (1521–1566), who ceased
relations with Tibet.
</item 6>

<item 7>
Nanjing
Both the Qing viceroy and the Taiping king resided in buildings that would later be known as the Presidential Palace. When Qing forces led by Zeng Guofan retook
the city in 1864, a massive slaughter occurred in the city with over 100,000 estimated to have committed suicide or fought to the death. Since the Taiping
Rebellion began, Qing forces allowed no rebels speaking its dialect to surrender. This policy of mass murder of civilians occurred in Nanjing.
</item 7>

<item 8>
Strasbourg
Strasbourg (/ˈstræzbɜːrɡ/, French pronunciation: ​[stʁaz.buʁ, stʁas.buʁ]; Alsatian: Strossburi; German: Straßburg, [ˈʃtʁaːsbʊɐ̯k]) is the capital and largest
city of the Alsace-Champagne-Ardenne-Lorraine (ACAL) region in eastern France and is the official seat of the European Parliament. Located close to the border
with Germany, it is the capital of the Bas-Rhin département. The city and the region of Alsace were historically predominantly Alemannic-speaking, hence the
city's Germanic name. In 2013, the city proper had 275,718 inhabitants, Eurométropole de Strasbourg (Greater Strasbourg) had 475,934 inhabitants and the
Arrondissement of Strasbourg had 482,384 inhabitants.
</item 8>

<item 9>
Nanjing
Nanjing, with a total land area of 6,598 square kilometres (2,548 sq mi), is situated in the heartland of drainage area of lower reaches of Yangtze River, and
in Yangtze River Delta, one of the largest economic zones of China. The Yangtze River flows past the west side and then north side of Nanjing City, while the
Ningzheng Ridge surrounds the north, east and south side of the city. The city is 300 kilometres (190 mi) west-northwest of Shanghai, 1,200 kilometres (750 mi)
south-southeast of Beijing, and 1,400 kilometres (870 mi) east-northeast of Chongqing. The downstream Yangtze River flows from Jiujiang, Jiangxi, through Anhui
and Jiangsu to East Sea, north to drainage basin of downstream Yangtze is Huai River basin and south to it is Zhe River basin, and they are connected by the
Grand Canal east to Nanjing.
</item 9>

<item 10>
Qing dynasty
Yet controlling the "Mandate of Heaven" was a daunting task. The vastness of China's territory meant that there were only enough banner troops to garrison key
cities forming the backbone of a defense network that relied heavily on surrendered Ming soldiers. In addition, three surrendered Ming generals were singled out
for their contributions to the establishment of the Qing dynasty, ennobled as feudal princes (藩王), and given governorships over vast territories in Southern
China. The chief of these was Wu Sangui, who was given the provinces of Yunnan and Guizhou, while generals Shang Kexi and Geng Jingzhong were given Guangdong
and Fujian provinces respectively.
</item 10>

<item 11>
Sino-Tibetan relations during the Ming dynasty
According to Chen, the Ming officer of Hezhou (modern day Linxia) informed the Hongwu Emperor that the general situation in Dbus and Gtsang "was under control,"
and so he suggested to the emperor that he offer the second Phagmodru ruler, Jamyang Shakya Gyaltsen, an official title. According to the Records of the
Founding Emperor, the Hongwu Emperor issued an edict granting the title "Initiation State Master" to Sagya Gyaincain, while the latter sent envoys to the Ming
court to hand over his jade seal of authority along with tribute of colored silk and satin, statues of the Buddha, Buddhist scriptures, and sarira.
</item 11>

<item 12>
Pesanggrahan, South Jakarta
Pesanggrahan is a subdistrict of South Jakarta, one of the administrative city which forms the capital territory of Jakarta, Indonesia. The Pesanggrahan River
flows along the eastern edge of Pesanggrahan Subdistrict. To the west of Pesanggrahan Subdistrict is Tangerang Regency, Banten Province.
</item 12>

<item 13>
Sino-Tibetan relations during the Ming dynasty
In order to seek out the Karmapa, the Yongle Emperor dispatched his eunuch Hou Xian and the Buddhist monk Zhi Guang (d. 1435) to Tibet. Traveling to Lhasa
either through Qinghai or via the Silk Road to Khotan, Hou Xian and Zhi Guang did not return to Nanjing until 1407.
</item 13>

<item 14>
German military administration in occupied France during World War II
Military Administration in France Militärverwaltung in Frankreich Occupation de la France par l'Allemagne 1940 -- 1944 Flag Emblem German (pink) and Italian
(green) occupation zones of France: the zone occupée, the zone libre, the zone interdite, the Military Administration in Belgium and Northern France, and
annexed Alsace - Lorraine. Status Territory under German military administration Capital Paris Military Commander 1940 -- 1942 Otto von Stülpnagel 1942 -- 1944
Carl - Heinrich von Stülpnagel 1944 Karl Kitzinger Historical era World War II Second Compiègne armistice 22 June 1940 Case Anton 11 November 1942 Liberation of
Paris 25 August 1944 Preceded by Succeeded by French Third Republic Provisional Government of the French Republic
</item 14>

<item 15>
Hong Liangji
Hong Liangji (, 1746–1809), courtesy names Junzhi (君直) and Zhicun (稚存), was a Chinese scholar, statesman, political theorist, and philosopher. He was most
famous for his critical essay to the Jiaqing Emperor, which resulted in his banishment to Yili in Xinjiang. In modern times, he is best remembered for his essay
"Zhi Ping Pian" (, "On Governance and Well-being of the Empire") on population growth and its sociopolitical consequence, in which he raised many of the same
issues that were raised by Malthus writing during the same period in England.
</item 15>

<item 16>
Grand Army of the Republic Hall (Johnstown, Pennsylvania)
Grand Army of the Republic Hall is a historic clubhouse building located at Johnstown, Cambria County, Pennsylvania. It was built in 1893, and is a three-story
brick building with a flat roof, three bays by seven bays. The front facade features two carved stone insets with a cannon and crossed sword motif. It was built
by the local chapter of the Grand Army of the Republic and later converted to offices. The building was damaged in the Flood of 1977.
</item 16>

<item 17>
Zhejiang
The Song dynasty reëstablished unity around 960. Under the Song, the prosperity of South China began to overtake that of North China. After the north was lost
to the Jurchen Jin dynasty in 1127 following the Jingkang Incident, Hangzhou became the capital of the Southern Song under the name Lin'an. Renowned for its
prosperity and beauty, it may have been the largest city in the world at the time. From then on, north Zhejiang and neighboring south Jiangsu have been
synonymous with luxury and opulence in Chinese culture. The Mongol conquest and the establishment of the Yuan dynasty in 1279 ended Hangzhou's political clout,
but its economy continued to prosper. Marco Polo visited the city, which he called "Kinsay" (after the Chinese Jingshi, meaning "Capital City") claiming it was
"the finest and noblest city in the world".
</item 17>

<item 18>
Piang Luang
Piang Luang () is a "tambon" (subdistrict) of Wiang Haeng District, in Chiang Mai Province, Thailand. In 2005 it had a total population of 16,757 people. The
"tambon" contains 9 villages. The town lies near the border with Shan State, Burma.
</item 18>

<item 19>
Ban Pae
Ban Pae () is a "tambon" (sub-district) of Chom Thong District, in Chiang Mai Province, Thailand. In 2005 it had a population of 12,050 people. The "tambon"
contains 18 villages.
</item 19>

<item 20>
Ban Pha Tang
Ban Pha Tang or Ban Phatang is a small town in Vientiane Province, Laos. It is located north along Route 13 from Vang Vieng, north of Ban Pakpo, on the bank of
the Nam Song River. From Ban Pha Tang, the road climbs steeply to Ban Phahom, Ban Thieng and Muang Kasi. Lonely Planet describes it as a "pretty riverside
village named after Pha Tang, a towering limestone cliff. The town's bridge offers a very photogenic view of its namesake." Phatang Resort lies to the south of
the settlement.
</item 20>

<item 21>
Toul
In 612, King Theudebert II of Austrasia was defeated by King Theuderic II of Burgundy near Toul. By the Treaty of Meerssen of 870, Toul became part of East
Francia, the later Holy Roman Empire. During the High Middle Ages, it became a Free Imperial City. Toul was annexed to France by King Henry II in 1552; this was
recognized by the Holy Roman Empire in the Peace of Westphalia of 1648. It then was a part of the French province of the Three Bishoprics.
</item 21>

<item 22>
Landover, Maryland
Landover is an unincorporated community and census-designated place in Prince George's County, Maryland, United States. Landover is located within very close
proximity to Washington D.C. although it does not directly border Washington D.C. unlike its neighboring communities, Chapel Oaks and Fairmount Heights, which
directly border Washington D.C. and go all the way up to/ touch the Maryland/ D.C. line. As of the 2010 census it had a population of 23,078.
</item 22>

<item 23>
Territory of Papua
In 1949, the Territory and the Territory of New Guinea were established in an administrative union by the name of the Territory of Papua and New Guinea. That
administrative union was renamed as Papua New Guinea in 1971. Notwithstanding that it was part of an administrative union, the Territory of Papua at all times
retained a distinct legal status and identity; it was a Possession of the Crown whereas the Territory of New Guinea was initially a League of Nations mandate
territory and subsequently a United Nations trust territory. This important legal and political distinction remained until the advent of the Independent State
of Papua New Guinea in 1975.
</item 23>

<item 24>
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
</item 24>

<item 25>
History of Georgia (U.S. state)
Georgia has had five different capitals in its history. The first was Savannah, the seat of government during British colonial rule, followed by Augusta,
Louisville, Milledgeville, and Atlanta, the capital city from 1868 to the present day. The state legislature has gathered for official meetings in other places,
most often in Macon and especially during the American Civil War.
</item 25>

<item 26>
Governor-General of the Philippines
Governor - General of the Philippines Residence Fort San Pedro (1565 -- 1572) Palacio del Gobernador (1572 -- 1863) Malacañang Palace (1863 -- 1945) Mansion
House (1942 -- 1945) Appointer Viceroy of New Spain Monarch of Spain Monarch of Great Britain President of the United States Emperor of Japan Precursor Various,
the barangay system Formation 27 April 1565 First holder Miguel López de Legazpi (under Spain) Dawsonne Drake (under Great Britain) Wesley Merritt (under the
United States) Masaharu Homma (under Japan) Final holder Diego de los Ríos (under Spain) Dawsonne Drake (under Great Britain) Frank Murphy (under the United
States) Tomoyuki Yamashita (under Japan) Abolished 6 October 1945 Succession President of the Philippines
</item 26>

<item 27>
Palermo
The city was founded in 734 BC by the Phoenicians as Ziz ('flower'). Palermo then became a possession of Carthage, before becoming part of the Roman Republic,
the Roman Empire and eventually part of the Byzantine Empire, for over a thousand years. The Greeks named the city Panormus meaning 'complete port'. From 831 to
1072 the city was under Arab rule during the Emirate of Sicily when the city first became a capital. The Arabs shifted the Greek name into Balarm, the root for
Palermo's present-day name. Following the Norman reconquest, Palermo became the capital of a new kingdom (from 1130 to 1816), the Kingdom of Sicily and the
capital of the Holy Roman Empire under Frederick II Holy Roman Emperor and Conrad IV of Germany, King of the Romans. Eventually Sicily would be united with the
Kingdom of Naples to form the Kingdom of the Two Sicilies until the Italian unification of 1860.
</item 27>

<item 28>
Modern history
The Qing dynasty (1644–1911) was founded after the fall of the Ming, the last Han Chinese dynasty, by the Manchus. The Manchus were formerly known as the
Jurchens. When Beijing was captured by Li Zicheng's peasant rebels in 1644, the Chongzhen Emperor, the last Ming emperor, committed suicide. The Manchus then
allied with former Ming general Wu Sangui and seized control of Beijing, which became the new capital of the Qing dynasty. The Mancus adopted the Confucian
norms of traditional Chinese government in their rule of China proper. Schoppa, the editor of The Columbia Guide to Modern Chinese History argues, "A date
around 1780 as the beginning of modern China is thus closer to what we know today as historical 'reality'. It also allows us to have a better baseline to
understand the precipitous decline of the Chinese polity in the nineteenth and twentieth centuries."
</item 28>

<item 29>
History of Germany (1945–1990)
The intended governing body of Germany was called the Allied Control Council. The commanders - in - chief exercised supreme authority in their respective zones
and acted in concert on questions affecting the whole country. Berlin, which lay in the Soviet (eastern) sector, was also divided into four sectors with the
Western sectors later becoming West Berlin and the Soviet sector becoming East Berlin, capital of East Germany.
</item 29>

<item 30>
Nanjing
The Xinhai Revolution led to the founding of the Republic of China in January 1912 with Sun Yat-sen as the first provisional president and Nanking was selected
as its new capital. However, the Qing Empire controlled large regions to the north, so revolutionaries asked Yuan Shikai to replace Sun as president in exchange
for the abdication of Puyi, the Last Emperor. Yuan demanded the capital be Beijing (closer to his power base).
</item 30>

<item 31>
Nanjing
A monument to the huge human cost of some of the gigantic construction projects of the early Ming dynasty is the Yangshan Quarry (located some 15–20 km (9–12
mi) east of the walled city and Ming Xiaoling mausoleum), where a gigantic stele, cut on the orders of the Yongle Emperor, lies abandoned, just as it was left
600 years ago when it was understood it was impossible to move or complete it.
</item 31>

<item 32>
Pfrang Association
Pfrang Association (also known as Pfrang) is a charitable organization based in Nanjing, China which raises money to assist with the education of children in
the poor and rural regions of Jiangsu Province. Its aim is to help overcome social inequality and as a result break the cycle of lack of education, poverty, and
crime.
</item 32>

<item 33>
Qing dynasty
On 12 February 1912, after rounds of negotiations, Longyu issued an imperial edict bringing about the abdication of the child emperor Puyi. This brought an end
to over 2,000 years of Imperial China and began an extended period of instability of warlord factionalism. The unorganized political and economic systems
combined with a widespread criticism of Chinese culture led to questioning and doubt about the future. In the 1930s, the Empire of Japan invaded Northeast China
and founded Manchukuo in 1932, with Puyi, as the emperor. After the invasion by the Soviet Union, Manchukuo collapsed in 1945.
</item 33>

<item 34>
Shire of Taringa
The Shire of Taringa is a former local government area of Queensland, Australia, located in western Brisbane. Its administrative centre was Taringa (now a
suburb of City of Brisbane). It existed from 1890 to 1925.
</item 34>

<item 35>
Abuja
Abuja (/ əˈbuːdʒə /) is the capital city of Nigeria located in the centre of the country within the Federal Capital Territory (FCT). It is a planned city and
was built mainly in the 1980s, replacing the country's most populous city of Lagos as the capital on 12 December 1991. Abuja's geography is defined by Aso Rock,
a 400 - metre (1,300 ft) monolith left by water erosion. The Presidential Complex, National Assembly, Supreme Court and much of the city extend to the south of
the rock. Zuma Rock, a 792 - metre (2,598 ft) monolith, lies just north of the city on the expressway to Kaduna.
</item 35>

<item 36>
Abuja
Abuja (/ əˈbuːdʒə /) is the capital city of Nigeria located in the centre of the country within the Federal Capital Territory (FCT). It is a planned city and
was built mainly in the 1980s, replacing the country's most populous city of Lagos as the capital on 12 December 1991. Abuja's geography is defined by Aso Rock,
a 400 - metre (1,300 ft) monolith left by water erosion. The Presidential Complex, National Assembly, Supreme Court and much of the city extend to the south of
the rock. Zuma Rock, a 792 - metre (2,598 ft) monolith, lies just north of the city on the road to Kaduna State.
</item 36>

<item 37>
Special economic zones of China
Since 1980, China has established special economic zones in Shenzhen, Zhuhai and Shantou in Guangdong Province and Xiamen in Fujian Province, and designated the
entire province of Hainan as a special economic zone. In August 1980, the National People's Congress (NPC) passed ``Regulations for The Special Economy Zone of
Guangdong Province ''and officially designated a portion of Shenzhen as the Shenzhen Special Economy Zone (SSEZ).
</item 37>

<item 38>
Consort Chen Farong
Emperor Ming died in 472, and was succeeded by his son Liu Yu (Emperor Houfei). Because Liu Zhun, as the emperor's brother, carried the title of Prince of
Ancheng, Consort Chen was honored as the Princess Dowager of Ancheng. After the impulsive and violent Emperor Houfei was assassinated in 477, the general Xiao
Daocheng effectively took over the government and made Liu Zhun a puppet emperor. Consort Chen, as the emperor's mother, was honored as "Consort Dowager" (皇太妃)
but not as empress dowager—that title belonged to Emperor Ming's wife Empress Wang. Xiao forced Emperor Shun to yield the throne to him in 479, ending Liu Song
and starting Southern Qi, and Emperor Shun was created the Prince of Ruyin. Accordingly, Consort Chen became known as the Princess Dowager of Ruyin. Later that
year, the former Emperor Shun was killed by soldiers who were supposed to protect him, and Xiao then ordered a general killing of the Liu clan. It appeared
unlikely that Consort Chen would have been killed in the slaughter, although it is not known when she died.
</item 38>

<item 39>
Carantania
In 828, Carantania finally became a margraviate of the Carolingian Empire. The local princes were deposed for following the anti-Frankish rebellion of the Lower
Pannonian prince Ljudevit Posavski and replaced by a Germanic (primarily Bavarian) ascendancy. By the 843 Treaty of Verdun, it passed into the hands of Louis
the German (804–876) who, according to the "Annales Fuldenses" (863), gave the title of a "prefect of the Carantanians" ("praelatus Carantanis") to his eldest
son Carloman. In 887 Arnulf of Carinthia (850–899), a grandson of Louis the German, assumed his title of King of the East Franks and became the first Duke of
Carinthia.
</item 39>

<item 40>
History of the Ming dynasty
Despite greater efficiency, there were still factors which the government could not control that limited the transportation of taxed grain; for example, in 1420
a widespread crop failure and poor harvest dramatically reduced the tax grain delivered to the central government.
</item 40>

<item 41>
Nanjing
Over two centuries after the removal of the capital to Beijing, Nanjing was destined to become the capital of a Ming emperor one more time. After the fall of
Beijing to Li Zicheng's rebel forces and then to the Manchu-led Qing dynasty in the spring of 1644, the Ming prince Zhu Yousong was enthroned in Nanjing in June
1644 as the Hongguang Emperor. His short reign was described by later historians as the first reign of the so-called Southern Ming dynasty.
</item 41>

<item 42>
History of the Ming dynasty
After lying dormant and dilapidated for decades, the Grand Canal was restored under the Yongle Emperor's rule from 1411 -- 1415. The impetus for restoring the
canal was to solve the perennial problem of shipping grain north to Beijing. Shipping the annual 4,000,000 shi (one shi is equal to 107 liters) was made
difficult with an inefficient system of shipping grain through the East China Sea or by several different inland canals that necessitated the transferring of
grain onto several different barge types in the process, including shallow and deep - water barges. William Atwell quotes Ming dynasty sources that state the
amount of collected tax grain was actually 30 million shi (93 million bushels), much larger than what Brook notes. The Yongle Emperor commissioned some 165,000
workers to dredge the canal bed in western Shandong and built a series of fifteen canal locks. The reopening of the Grand Canal had implications for Nanjing as
well, as it was surpassed by the well - positioned city of Suzhou as the paramount commercial center of China.
</item 42>

<item 43>
Princess Pei
Princess Pei (裴王后, personal name unknown) (died 354) was the wife of the Chinese state Former Liang's ruler Zhang Chonghua. Very little is known about her,
including when Zhang Chonghua made her his princess. After Zhang Chonghua's death in 353, Zhang Chonghua's brother Zhang Zuo served as regent, and in early 354,
he formally took over the role of ruler, with the approval of the mother of Zhang Chonghua, Princess Dowager Ma (who was said to have had an affair with him).
He then, for reasons unknown, executed Princess Pei.
</item 43>

<item 44>
Qing dynasty
In the wake of these external defeats, the Guangxu Emperor initiated the Hundred Days' Reform of 1898. Newer, more radical advisers such as Kang Youwei were
given positions of influence. The emperor issued a series of edicts and plans were made to reorganize the bureaucracy, restructure the school system, and
appoint new officials. Opposition from the bureaucracy was immediate and intense. Although she had been involved in the initial reforms, the empress dowager
stepped in to call them off, arrested and executed several reformers, and took over day-to-day control of policy. Yet many of the plans stayed in place, and the
goals of reform were implanted.
</item 44>

<item 45>
Liu Piguang
Liu Piguang (; died 154 BC) was the ninth son of Liu Fei and grandson of Emperor Gaozu of Han. When Liu Ze, Prince of Qi, died without an heir in 165 BC,
Emperor Wen of Han divided the Qi territory in the land among the living sons of Liu Fei. In 164, Piguang was named Prince of Jinan and received part of the
former Qi land. In 154 BC, he joined the Rebellion of the Seven States initiated by Liu Pi, Prince of Wu. Piguang was defeated and killed in battle with
generals Dou Ying and Zhou Yafu. His land was returned to Han and his title was abolished.
</item 45>

<item 46>
Qing dynasty
The formal structure of the Qing government centered on the Emperor as the absolute ruler, who presided over six Boards (Ministries[c]), each headed by two
presidents[d] and assisted by four vice presidents.[e] In contrast to the Ming system, however, Qing ethnic policy dictated that appointments were split between
Manchu noblemen and Han officials who had passed the highest levels of the state examinations. The Grand Secretariat,[f] which had been an important
policy-making body under the Ming, lost its importance during the Qing and evolved into an imperial chancery. The institutions which had been inherited from the
Ming formed the core of the Qing "Outer Court," which handled routine matters and was located in the southern part of the Forbidden City.
</item 46>

<item 47>
County of Ravensberg
After the War of the Jülich succession, in the Treaty of Xanten in 1614, the County of Ravensberg came to the Margraviate of Brandenburg, which became the
Kingdom of Prussia in 1701, and was administered within Minden-Ravensberg from 1719–1807, when it was dissolved during the Napoleonic Wars.
</item 47>

<item 48>
Pacific War
Chinese forces totaled 110,000 men in 20 divisions. They were supported by about 400 aircraft from Chinese and American air forces. Chinese forces achieved a
decisive victory and launched a large counterattack in this campaign. Concurrently, the Chinese managed to repel a Japanese offensive in Henan and Hubei.
Afterwards, Chinese forces retook Hunan and Hubei provinces in South China. Chinese launched a counter offensive to retake Guangxi which was the last major
Japanese stronghold in South China. In August 1945, Chinese forces successfully retook Guangxi.[citation needed]
</item 48>

<item 49>
Gallia Belgica
Provincia Belgica Province of the Roman Empire 22 BC -- 5th century Capital Durocortorum (modern Reims) Augusta Treverorum (modern Trier) Historical era
Antiquity Established after the Gallic Wars 22 BC Ended with Frankish Kingdoms 5th century Today part of Belgium France Luxembourg Germany < 90 Netherlands < 90
</item 49>

<item 50>
Pangi Territory
Pangi Territory is an administrative area in Maniema Province of the Democratic Republic of the Congo. The headquarters is the town of Pangi.
</item 50>

<item 51>
Buckingham Palace
At the centre of this wing is the famous balcony with the Centre Room behind its glass doors. This is a Chinese-style saloon enhanced by Queen Mary, who,
working with the designer Sir Charles Allom, created a more "binding" Chinese theme in the late 1920s, although the lacquer doors were brought from Brighton in
1873. Running the length of the piano nobile of the east wing is the great gallery, modestly known as the Principal Corridor, which runs the length of the
eastern side of the quadrangle. It has mirrored doors, and mirrored cross walls reflecting porcelain pagodas and other oriental furniture from Brighton. The
Chinese Luncheon Room and Yellow Drawing Room are situated at each end of this gallery, with the Centre Room obviously placed in the centre.
</item 51>

<item 52>
History of Vietnam
In 207 BC, Qin warlord Triệu Đà (pinyin: Zhao Tuo) established his own independent kingdom in present - day Guangdong / Guangxi area. He proclaimed his new
kingdom as Nam Việt (pinyin: Nanyue), starting the Triệu dynasty. Triệu Đà later appointed himself a commandant of central Guangdong, closing the borders and
conquering neighboring districts and titled himself ``King of Nam Viet ''In 179 BC, he defeated King An Dương Vương and annexed Âu Lạc.
</item 52>

<item 53>
Chongzuo
Chóngzuǒ (; ) is a prefecture-level city in the south of Guangxi Zhuang Autonomous Region along the Sino-Vietnamese border. It is home to one of China's largest
Zhuang populations.
</item 53>

<item 54>
Tang dynasty
Zhu Wen, originally a salt smuggler who had served under the rebel Huang Chao, surrendered to Tang forces. By helping to defeat Huang, he was renamed Zhu
Quanzhong and granted a series of rapid military promotions to military governor of Xuanwu Circuit. Zhu later conquered many circuits and became the most
powerful warlord. In 903 he controlled the imperial court and forced Emperor Zhaozong of Tang moved the capital to Luoyang, preparing to take the throne
himself. In 904 Zhu assassinated Emperor Zhaozong to replace him with the emperor's young son Emperor Ai of Tang. In 905 Zhu executed 9 brothers of Emperor Ai
as well as many officials and Empress Dowager He. In 907 the Tang dynasty was ended when Zhu deposed the Emperor Ai and took the throne for himself (known
posthumously as Emperor Taizu of Later Liang). He established the Later Liang, which inaugurated the Five Dynasties and Ten Kingdoms period. A year later Zhu
had the deposed Emperor Ai poisoned to death.
</item 54>

<item 55>
Liu Yin (Southern Han)
Liu Yin (劉隱) (874 – April 4, 911), formally Prince Xiang of Nanhai (南海襄王), later further posthumously honored Emperor Xiang (襄皇帝) with the temple name of
Liezong (烈宗) by his younger brother Liu Yan, was a warlord late in the Chinese dynasty Tang Dynasty and Tang's succeeding dynasty Later Liang of the Five
Dynasties and Ten Kingdoms period, who ruled Qinghai Circuit (清海, headquartered in modern Guangzhou, Guangdong) as its military governor ("Jiedushi"). It was on
the basis of his rule that Liu Yan was later able to establish the state of Southern Han.
</item 55>

<item 56>
Kaliningrad
Kaliningrad (Russian: Калининград, IPA: (kəljɪnjɪnˈɡrat); former German name: Königsberg; Yiddish: קעניגסבערג, Kenigsberg; Russian: Кёнигсберг, tr. Kyonigsberg;
Old Prussian: Twangste, Kunnegsgarbs, Knigsberg) is the administrative center of Kaliningrad Oblast, a Russian exclave between Poland and Lithuania on the
Baltic Sea.
</item 56>

<item 57>
Guam
Guam (i/ˈɡwɑːm/ or /ˈɡwɒm/; Chamorro: Guåhån;[needs IPA] formally the Territory of Guam) is an unincorporated and organized territory of the United States.
Located in the northwestern Pacific Ocean, Guam is one of five American territories with an established civilian government. The capital city is Hagåtña, and
the most populous city is Dededo. In 2015, 161,785 people resided on Guam. Guamanians are American citizens by birth. Guam has an area of 544 km2 (210 sq mi)
and a density of 297/km² (770/sq mi). It is the largest and southernmost of the Mariana Islands, and the largest island in Micronesia. Among its municipalities,
Mongmong-Toto-Maite has the highest density at 1,425/km² (3,691/sq mi), whereas Inarajan and Umatac have the lowest density at 47/km² (119/sq mi). The highest
point is Mount Lamlam at 406 meters (1,332 ft) above sea level.
</item 57>

<item 58>
Nanjing
In the past 20 years, several commercial streets have been developed, hence the nightlife has become more diverse: there are shopping malls opening late in the
Xinjiekou CBD and Hunan Road. The well-established "Nanjing 1912" district hosts a wide variety of recreational facilities ranging from traditional restaurants
and western pubs to dance clubs. There are two major areas where bars are densely located; one is in 1912 block; the other is along Shanghai road and its
neighbourhood. Both are popular with international residents of the city.
</item 58>

<item 59>
Place du Colonel Fabien
The headquarters of the French Communist Party, designed by the Brazilian communist and utilitarian architect Oscar Niemeyer is located here, as is a station of
the Paris Métro. Nearby is the former location of the medieval Gibbet of Montfaucon, a multi-tiered gibbet that was for most of its history outside Paris' city
walls.
</item 59>

<item 60>
Verdun
Verdun was part of the middle kingdom of Lotharingia, and in 1374 it became a free imperial city of the Holy Roman Empire. The Bishopric of Verdun formed
together with Tull (Toul) and Metz the Three Bishoprics, which were annexed by France in 1552 (recognized in 1648 by the Peace of Westphalia).
</item 60>

<item 61>
An Phú District
An Phú is a district of An Giang Province in the Mekong Delta region of Vietnam on the border with Cambodia. An Phú juts out at the western edge of Vietnam into
Cambodia. As of 2003 the district had a population of 178,613. The district covers an area of 226 km². The district capital lies at An Phú town.
</item 61>

<item 62>
Princess Pingyi
It is not known when she was born to Yuan Dan (元亶) the Prince of Qinghe, a grandson of Emperor Xiaowen, but what is known is that during the reign of Emperor
Xiaowu (532-535), she was created the Princess Pingyi. In 534, Emperor Xiaowu, seeking to escape the grasp of Gao Huan, fled west from the capital Luoyang to
the domain of the independent general Yuwen Tai. Gao Huan subsequently made her brother Yuan Shanjian emperor (as Emperor Xiaojing), signifying a division of
Northern Wei into Eastern Wei (with Emperor Xiaojing as emperor) and Western Wei (with Emperor Xiaowu as emperor). She was subsequently given to Gao Huan's son
Gao Cheng as his wife, although the date of the marriage is not known.
</item 62>

<item 63>
History of Beijing
The city of Beijing has a long and rich history that dates back over 3,000 years. Prior to the unification of China by the First Emperor in 221 BC, Beijing had
been for centuries the capital of the ancient states of Ji and Yan. During the first millennia of imperial rule, Beijing was a provincial city in northern
China. Its stature grew in the 10th to the 13th centuries when the nomadic Khitan and forest - dwelling Jurchen peoples from beyond the Great Wall expanded
southward and made the city a capital of their dynasties, the Liao and Jin. When Kublai Khan made Dadu the capital of the Mongol - led Yuan dynasty (1279 --
1368), all of China was ruled from Beijing for the first time.
</item 63>

<item 64>
Pacific War
By 1937, Japan controlled Manchuria and was ready to move deeper into China. The Marco Polo Bridge Incident on 7 July 1937 provoked full-scale war between China
and Japan. The Nationalist and Communist Chinese suspended their civil war to form a nominal alliance against Japan, and the Soviet Union quickly lent support
by providing large amount of materiel to Chinese troops. In August 1937, Generalissimo Chiang Kai-shek deployed his best army to fight about 300,000 Japanese
troops in Shanghai, but, after three months of fighting, Shanghai fell. The Japanese continued to push the Chinese forces back, capturing the capital Nanking in
December 1937 and committed which was known as Nanking Massacre. In March 1938, Nationalist forces won their first victory at Taierzhuang. but then the city of
Xuzhou was taken by Japanese in May. In June 1938, Japan deployed about 350,000 troops to invade Wuhan and captured it in October. The Japanese achieved major
military victories, but world opinion—in particular in the United States—condemned Japan, especially after the Panay Incident.
</item 64>

<item 65>
Sino-Tibetan relations during the Ming dynasty
Even though the Gelug exchanged gifts with and sent missions to the Ming court up until the 1430s, the Gelug was not mentioned in the Mingshi or the Mingshi Lu.
On this, historian Li Tieh-tseng says of Tsongkhapa's refusal of Ming invitations to visit the Yongle Emperor's court:
</item 65>

<item 66>
History of Germany
The concept of Germany as a distinct region in central Europe can be traced to Roman commander Julius Caesar, who referred to the unconquered area east of the
Rhine as Germania, thus distinguishing it from Gaul (France), which he had conquered. The victory of the Germanic tribes in the Battle of the Teutoburg Forest
(AD 9) prevented annexation by the Roman Empire, although the Roman provinces of Germania Superior and Germania Inferior were established along the Rhine.
Following the Fall of the Western Roman Empire, the Franks conquered the other West Germanic tribes. When the Frankish Empire was divided among Charlemagne's
heirs in 843, the eastern part became East Francia. In 962, Otto I became the first emperor of the Holy Roman Empire, the medieval German state.
</item 66>

<item 67>
Qing dynasty
Early during the Taiping Rebellion, Qing forces suffered a series of disastrous defeats culminating in the loss of the regional capital city of Nanjing in 1853.
Shortly thereafter, a Taiping expeditionary force penetrated as far north as the suburbs of Tianjin, the imperial heartlands. In desperation the Qing court
ordered a Chinese official, Zeng Guofan, to organize regional and village militias into an emergency army called tuanlian. Zeng Guofan's strategy was to rely on
local gentry to raise a new type of military organization from those provinces that the Taiping rebels directly threatened. This new force became known as the
Xiang Army, named after the Hunan region where it was raised. The Xiang Army was a hybrid of local militia and a standing army. It was given professional
training, but was paid for out of regional coffers and funds its commanders — mostly members of the Chinese gentry — could muster. The Xiang Army and its
successor, the Huai Army, created by Zeng Guofan's colleague and mentee Li Hongzhang, were collectively called the "Yong Ying" (Brave Camp).
</item 67>

<item 68>
Hokkien
In 677 (during the reign of Emperor Gaozong), Chen Zheng (陳政), together with his son Chen Yuanguang (陳元光), led a military expedition to pacify the rebellion in
Fujian. They settled in Zhangzhou and brought the Middle Chinese phonology of northern China during the 7th century into Zhangzhou; In 885, (during the reign of
Emperor Xizong of Tang), the two brothers Wang Chao (王潮) and Wang Shenzhi (王審知), led a military expedition force to pacify the Huang Chao rebellion. They
brought the Middle Chinese phonology commonly spoken in Northern China into Zhangzhou. These two waves of migrations from the north generally brought the
language of northern Middle Chinese into the Fujian region. This then gradually evolved into the Zhangzhou dialect.
</item 68>

<item 69>
Sino-Tibetan relations during the Ming dynasty
Despite this glowing message by the Emperor, Chan writes that a year later in 1446, the Ming court cut off all relations with the Karmapa hierarchs. Until then,
the court was unaware that Deshin Shekpa had died in 1415. The Ming court had believed that the representatives of the Karma Kagyu who continued to visit the
Ming capital were sent by the Karmapa.
</item 69>

<item 70>
Grand Palace
The Grand Palace (, ) is a complex of buildings at the heart of Bangkok, Thailand. The palace has been the official residence of the Kings of Siam (and later
Thailand) since 1782. The king, his court, and his royal government were based on the grounds of the palace until 1925. King Bhumibol Adulyadej (Rama IX),
resided at the Chitralada Royal Villa and his successor King Vajiralongkorn (Rama X) at the Amphorn Sathan Residential Hall, both in the Dusit Palace, but the
Grand Palace is still used for official events. Several royal ceremonies and state functions are held within the walls of the palace every year. The palace is
one of the most popular tourist attractions in Thailand.
</item 70>

<item 71>
Strasbourg
With a population of 768,868 in 2012, Strasbourg's metropolitan area (only the part of the metropolitan area on French territory) is the ninth largest in France
and home to 13% of the ACAL region's inhabitants. The transnational Eurodistrict Strasbourg-Ortenau had a population of 915,000 inhabitants in 2014.
</item 71>

<item 72>
Archangelgorod Governorate
Archangelgorod Governorate (, "Arkhangelogorodskaya guberniya"), or the Government of Archangelgorod, was an administrative division (a "guberniya") of the
Tsardom of Russia and then the Russian Empire, which existed from 1708 until 1780. Its seat was in Archangel (modern Arkhangelsk). The governorate was located
in the north of the Russian Empire and bordered Siberia Governorate in the east, Kazan Governorate in the southeast, Moscow and Ingermanland Governorates in the
southwest, Sweden (later independent Finland) in the west, and Norway in north-west. In the north, the governorate was limited by the White and Barents Seas.
</item 72>

<item 73>
Nanjing
Nanjing has some of the oldest and finest museums in China. Nanjing Museum, formerly known as National Central Museum during ROC period, is the first modern
museum and remains as one of the leading museums in China having 400,000 items in its permanent collection,. The museum is notable for enormous collections of
Ming and Qing imperial porcelain, which is among the largest in the world. Other museums include the City Museum of Nanjing in the Chaotian Palace, the Oriental
Metropolitan Museum, the China Modern History Museum in the Presidential Palace, the Nanjing Massacre Memorial Hall, the Taiping Kingdom History Museum,
Jiangning Imperial Silk Manufacturing Museum, Nanjing Yunjin Museum, Nanjing City Wall Cultural Museum, Nanjing Customs Museum in Ganxi House, Nanjing
Astronomical History Museum, Nanjing Paleontological Museum, Nanjing Geological Museum, Nanjing Riverstones Museum, and other museums and memorials such Zheng
He Memorial, Jinling Four Modern Calligraphers Memorial.
</item 73>

<item 74>
Nanjing
Archaeological discovery shows that "Nanjing Man" lived in more than 500 thousand years ago. Zun, a kind of wine vessel, was found to exist in Beiyinyangying
culture of Nanjing in about 5000 years ago. In the late period of Shang dynasty, Taibo of Zhou came to Jiangnan and established Wu state, and the first stop is
in Nanjing area according to some historians based on discoveries in Taowu and Hushu culture. According to legend,[which?] Fuchai, King of the State of Wu,
founded a fort named Yecheng (冶城) in today's Nanjing area in 495 BC. Later in 473 BC, the State of Yue conquered Wu and constructed the fort of Yuecheng (越城) on
the outskirts of the present-day Zhonghua Gate. In 333 BC, after eliminating the State of Yue, the State of Chu built Jinling Yi (金陵邑) in the western part of
present-day Nanjing. It was renamed Moling (秣陵) during reign of Qin Shi Huang. Since then, the city experienced destruction and renewal many times.
</item 74>

<item 75>
Harare
The city was founded in 1890 by the Pioneer Column, a small military force of the British South Africa Company, and named Fort Salisbury after the British prime
minister Lord Salisbury. Company administrators demarcated the city and ran it until Southern Rhodesia achieved responsible government in 1923. Salisbury was
thereafter the seat of the Southern Rhodesian (later Rhodesian) government and, between 1953 and 1963, the capital of the Central African Federation. It
retained the name Salisbury until 1982, when it was renamed Harare on the second anniversary of Zimbabwean independence.
</item 75>

<item 76>
Nanjing
Since then, the city experienced destruction and renewal many times.[citation needed] The area was successively part of Kuaiji, Zhang and Danyang prefectures in
Qin and Han dynasty, and part of Yangzhou region which was established as the nation's 13 supervisory and administrative regions in the 5th year of Yuanfeng in
Han dynasty (106 BC). Nanjing was later the capital city of Danyang Prefecture, and had been the capital city of Yangzhou for about 400 years from late Han to
early Tang.
</item 76>

<item 77>
Zhang Yaoling
Zhang Yaoling was the oldest son of his father Zhang Chonghua (Duke Jinglie) and therefore was designated his heir apparent. When Zhang Chonghua died in 353, he
succeeded Zhang Chonghua as the ruler of Former Liang (with the title Duke of Xiping), but actual power was in the hands of his uncle, Zhang Zuo the Marquess of
Changning. In early 354, Zhang Zuo, who had carried on an affair with Zhang Chonghua's mother Princess Dowager Ma, gained her support to take over as ruler, and
Zhang Yaoling was demoted to the title of Marquess of Liangning.
</item 77>

<item 78>
Parliament of South Africa
Parliament sits in Cape Town, even though the seat of government is in Pretoria. This dates back to the foundation of the Union, when there was disagreement
among the four provinces as to which city would be the national capital. As a compromise, Cape Town was designated the legislative capital, Bloemfontein the
judicial capital, and Pretoria the administrative capital. The African National Congress (ANC) government has proposed moving Parliament to Pretoria, arguing
that the present arrangement is cumbersome as ministers, civil servants and diplomats must move back and forth when Parliament is in session.
</item 78>

<item 79>
Mandate of Heaven
The prosperous Shang dynasty saw its rule filled with many outstanding accomplishments. Notably, the dynasty lasted for a considerable time during which 31
kings ruled over an extended period of 17 generations. During this period, the dynasty enjoyed a period of peace and tranquility in which citizens could make a
good living. The government was originally able to control most of its internal affairs due to the firm support provided by the people. As time went on,
however, the rulers' abuse of the other social classes led to social unrest and instability. The corruption in this dynasty created the conditions necessary for
a new ruling house to rise -- the Zhou dynasty. Rebellion against the Shang was led by Zhou Wu. They created the Mandate of Heaven to explain their right to
assume rule and presumed that the only way to hold the mandate was to rule well in the eyes of Heaven. They believed that the Shang ruling house had become
morally corrupt, and that the Shang leaders' loss of virtue entitled their own house to take over. The overthrow of the Shang Dynasty, they said, was in
accordance with the mandate given by Heaven.
</item 79>

<item 80>
Emperor Yuan of Liang
Emperor Yuan of Liang () (16 September 508 – 27 January 555), personal name Xiao Yi (蕭繹), courtesy name Shicheng (世誠), nickname Qifu (七符), was an emperor of the
Chinese Liang Dynasty. After his father Emperor Wu and brother Emperor Jianwen were successively taken hostage and controlled by the rebel general Hou Jing,
Xiao Yi was largely viewed as the "de facto" leader of Liang, and after defeating Hou in 552 declared himself emperor. In 554, after offending Yuwen Tai, the
paramount general of rival Western Wei, Western Wei forces descended on and captured his capital Jiangling (江陵, in modern Jingzhou, Hubei), executing him and
instead declaring his nephew Xiao Cha (Emperor Xuan) the Emperor of Liang.
</item 80>

<item 81>
Holy Roman Empire
In 768 Pepin's son Charlemagne became King of the Franks and began an extensive expansion of the realm. He eventually incorporated the territories of present -
day France, Germany, northern Italy, and beyond, linking the Frankish kingdom with Papal lands. On Christmas Day of 800, Pope Leo III crowned Charlemagne
emperor, restoring the title in the West for the first time in over three centuries.
</item 81>

<item 82>
Reichstag (North German Confederation)
The Reichstag was the Parliament of the North German Confederation (), founded after the Austro-Prussian War of 1866. It functioned until the establishment of
the German Empire in 1871. Parliamentary sessions were held in the same building as the Upper House of the Prussian Landtag, the Prussian House of Lords,
located at 3 Leipziger Straße in Berlin, Germany. The same location is now the home of the German Federal Bundesrat.
</item 82>

<item 83>
Nanjing
As the center of the empire, early-Ming Nanjing had worldwide connections. It was home of the admiral Zheng He, who went to sail the Pacific and Indian Oceans,
and it was visited by foreign dignitaries, such as a king from Borneo (Boni 渤泥), who died during his visit to China in 1408. The Tomb of the King of Boni, with
a spirit way and a tortoise stele, was discovered in Yuhuatai District (south of the walled city) in 1958, and has been restored.
</item 83>

<item 84>
Nanjing
The first emperor of the Ming dynasty, Zhu Yuanzhang (the Hongwu Emperor), who overthrew the Yuan dynasty, renamed the city Yingtian, rebuilt it, and made it
the dynastic capital in 1368. He constructed a 48 km (30 mi) long city wall around Yingtian, as well as a new Ming Palace complex, and government halls. It took
200,000 laborers 21 years to finish the project. The present-day City Wall of Nanjing was mainly built during that time and today it remains in good condition
and has been well preserved. It is among the longest surviving city walls in China. The Jianwen Emperor ruled from 1398 to 1402.
</item 84>

<item 85>
New Plaza Stadium
New Plaza Stadium (Simplified Chinese: 佛山新广场体育场) was a multi-use stadium in Foshan, China. It was used mostly for football matches and was one of the six
stadiums used for the 1991 FIFA Women's World Cup. The stadium was a capacity of 14,000 people.
</item 85>

<item 86>
Nanjing
Nanjing ( listen; Chinese: 南京, "Southern Capital") is the city situated in the heartland of lower Yangtze River region in China, which has long been a major
centre of culture, education, research, politics, economy, transport networks and tourism. It is the capital city of Jiangsu province of People's Republic of
China and the second largest city in East China, with a total population of 8,216,100, and legally the capital of Republic of China which lost the mainland
during the civil war. The city whose name means "Southern Capital" has a prominent place in Chinese history and culture, having served as the capitals of
various Chinese dynasties, kingdoms and republican governments dating from the 3rd century AD to 1949. Prior to the advent of pinyin romanization, Nanjing's
city name was spelled as Nanking or Nankin.
</item 86>

<item 87>
Qin Zhong
Qin Zhong or Zhong of Qin (, died 822 BC) was the fourth ruler of the state of Qin (r. 844 to 822 BC) during China's Zhou dynasty. Qin at the time was a small
fief that had been granted to his great-grandfather Feizi for his work breeding horses for King Xiao of Zhou. Qin Zhong succeeded his father Gongbo, who died in
845 BC. Their ancestral name was Ying ().
</item 87>

<item 88>
History of Beijing
From 1279 onward, with the exception of two interludes from 1368 to 1420 and 1928 to 1949, Beijing would remain as China's capital, serving as the seat of power
for the Ming dynasty (1421 -- 1644), the Manchu - led Qing dynasty (1644 -- 1912), the early Republic of China (1912 -- 1928) and now the People's Republic of
China (1949 -- present).
</item 88>

<item 89>
Lion
Singapore derives its name from the Malay words singa (lion) and pora (city/fortress), which in turn is from the Tamil-Sanskrit சிங்க singa सिंह siṃha and पुर
புர pura, which is cognate to the Greek πόλις, pólis. According to the Malay Annals, this name was given by a fourteenth-century Sumatran Malay prince Sang Nila
Utama, who, on alighting the island after a thunderstorm, spotted an auspicious beast that appeared to be a lion on the shore.The lion is a common motif in
Chinese art; it was first used in art during the late Spring and Autumn period (fifth or sixth century BC) and became more popular during the Han Dynasty (206
BC – AD 220) when imperial guardian lions started to be placed in front of imperial palaces for protection. Because lions have never been native to China, early
depictions were somewhat unrealistic; after the introduction of Buddhist art to China in the Tang Dynasty after the sixth century AD, lions were usually
depicted wingless with shorter, thicker bodies and curly manes.
</item 89>

<item 90>
Xingning Basin
Xingning Basin, located in Xingning, China, is the largest basin in east Guangdong province. It spans 302 km. Ostracode fossils from at least a dozen species in
ten genera have been found there, from both the Early and Late Cretaceous.
</item 90>

<item 91>
Twenty-First Army (Japan)
On October 12, the 18th and 104th Divisions landed, followed by command units the following day. By October 21, the provincial capital of Guangzhou was under
Japanese control. The IJA 5th Division continued to advance up the Pearl River and by November 5 had taken the city of Foshan. By the end of November, the
entire province was under Japanese control.
</item 91>

<item 92>
Pannonia
Some time between the years 102 and 107, between the first and second Dacian wars, Trajan divided the province into Pannonia Superior (western part with the
capital Carnuntum), and Pannonia Inferior (eastern part with the capitals in Aquincum and Sirmium). According to Ptolemy, these divisions were separated by a
line drawn from Arrabona in the north to Servitium in the south; later, the boundary was placed further east. The whole country was sometimes called the
Pannonias (Pannoniae).
</item 92>

<item 93>
Nanjing
Zhu Yousong, however, fared a lot worse than his ancestor Zhu Yuanzhang three centuries earlier. Beset by factional conflicts, his regime could not offer
effective resistance to Qing forces, when the Qing army, led by the Manchu prince Dodo approached Jiangnan the next spring. Days after Yangzhou fell to the
Manchus in late May 1645, the Hongguang Emperor fled Nanjing, and the imperial Ming Palace was looted by local residents. On June 6, Dodo's troops approached
Nanjing, and the commander of the city's garrison, Zhao the Earl of Xincheng, promptly surrendered the city to them. The Manchus soon ordered all male residents
of the city to shave their heads in the Manchu queue way. They requisitioned a large section of the city for the bannermen's cantonment, and destroyed the
former imperial Ming Palace, but otherwise the city was spared the mass murders and destruction that befell Yangzhou.
</item 93>

<item 94>
Mueang Phan
Mueang Phan () is a village and "tambon" (subdistrict) of Phan District, in Chiang Rai Province, Thailand. In 2005 it had a total population of 19,326 people.
The "tambon" contains 25 villages.
</item 94>

<item 95>
Guangling District
Guangling District () is one of three districts of Yangzhou, Jiangsu province, China. The district includes the eastern half of Yangzhou's main urban area
(including Yangzhou's historic center within the former city wall), and the city's eastern suburbs. The other half of the city's main urban area is in Hanjiang
District.
</item 95>

<item 96>
Greater Metropolitan Area of Minho
Greater Metropolitan Area of Minho () is a former administrative division in Portugal. Founded in 2004, it consisted of 12 municipalities in the north of the
country: Amares, Barcelos, Braga, Cabeceiras de Basto, Fafe, Guimarães, Póvoa de Lanhoso, Terras de Bouro, Vieira do Minho, Vila Nova de Famalicão, Vila Verde
and Vizela, all of them part of the former Braga District. It was disbanded in 2009, when the intermunicipal communities Ave and Cávado were formed.
</item 96>

<item 97>
Modern history
In 1912, the Republic of China was established and Sun Yat-sen was inaugurated in Nanjing as the first Provisional President. But power in Beijing already had
passed to Yuan Shikai, who had effective control of the Beiyang Army, the most powerful military force in China at the time. To prevent civil war and possible
foreign intervention from undermining the infant republic, leaders agreed to Army's demand that China be united under a Beijing government. On March 10, in
Beijing, Shikai was sworn in as the second Provisional President of the Republic of China.
</item 97>

<item 98>
Zhongshan Bridge
The Zhongshan Bridge was the first permanent bridge over the Yellow River. The bridge located in Lanzhou, Gansu. Construction of the bridge began in 1907 and
the bridge was completed in 1909.
</item 98>

<item 99>
Franco-Prussian War
While the republican government was amenable to war reparations or ceding colonial territories in Africa or in South East Asia to Prussia, Favre on behalf of
the Government of National Defense, declared on 6 September that France would not "yield an inch of its territory nor a stone of its fortresses." The republic
then renewed the declaration of war, called for recruits in all parts of the country and pledged to drive the German troops out of France by a guerre à
outrance. Under these circumstances, the Germans had to continue the war, yet could not pin down any proper military opposition in their vicinity. As the bulk
of the remaining French armies were digging-in near Paris, the German leaders decided to put pressure upon the enemy by attacking Paris. By September 15, German
troops reached the outskirts of the fortified city. On September 19, the Germans surrounded it and erected a blockade, as already established at Metz.
</item 99>

<item 100>
Sino-Tibetan relations during the Ming dynasty
Chen Qingying, Professor of History and Director of the History Studies Institute under the China Tibetology Research Center in Beijing, writes that the Ming
court conferred new official positions on ex-Yuan Tibetan leaders of the Phachu Kargyu and granted them lower-ranking positions. Of the county (zong or dzong)
leaders of Neiwo Zong and Renbam Zong, Chen states that when "the Emperor learned the actual situation of the Phachu Kargyu, the Ming court then appointed the
main Zong leaders to be senior officers of the Senior Command of Dbus and Gtsang." The official posts that the Ming court established in Tibet, such as senior
and junior commanders, offices of Qianhu (in charge of 1,000 households), and offices of Wanhu (in charge of 10,000 households), were all hereditary positions
according to Chen, but he asserts that "the succession of some important posts still had to be approved by the emperor," while old imperial mandates had to be
returned to the Ming court for renewal.
</item 100>
=== END ITEM id=da865d6ca087d640 ===
