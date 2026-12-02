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

=== ITEM id=0203f991538df4bd ===
Gold sentences and facts:
Sentence 0: Beijing ( / beɪˈdʒɪŋ / ; Mandarin : ( pèi. tɕíŋ ) ( listen ) ) , formerly romanized as Peking , is the capital of the People 's Republic of China , the world 's second most populous city proper , and most populous capital city . The city , located in northern China , is governed as a direct - controlled municipality under the national government with 16 urban , suburban , and rural districts . Beijing Municipality is surrounded by Hebei Province with the exception of neighboring Tianjin Municipality to the southeast ; together the three divisions form the Jingjinji metropolitan region and the national capital region of China .
  Fact 0.0: Beijing is the capital of the People's Republic of China.
  Fact 0.1: Beijing was formerly romanized as Peking.
  Fact 0.2: Beijing is the world's second most populous city proper.
  Fact 0.3: Beijing is the most populous capital city.
  Fact 0.4: Beijing is located in northern China.
  Fact 0.5: Beijing is governed as a direct-controlled municipality under the national government.
  Fact 0.6: Beijing has 16 urban, suburban, and rural districts.
  Fact 0.7: Beijing Municipality is surrounded by Hebei Province, except for the neighboring Tianjin Municipality to the southeast.
  Fact 0.8: Beijing Municipality, Hebei Province, and Tianjin Municipality together form the Jingjinji metropolitan region.
  Fact 0.9: Beijing Municipality, Hebei Province, and Tianjin Municipality together form the national capital region of China.
Sentence 1: Over the past 3,000 years , the city of Beijing has had numerous other names . The name Beijing , which means `` Northern Capital '' ( from the Chinese characters 北 for north and 京 for capital ) , was applied to the city in 1403 during the Ming dynasty to distinguish the city from Nanjing ( the `` Southern Capital '' ) . The English spelling is based on the pinyin romanization of the two characters as they are pronounced in Standard Mandarin . An older English spelling , Peking , is the postal romanization of the same two characters as they are pronounced in Chinese dialects spoken in the southern port towns first visited by European traders and missionaries . Those dialects preserve the Middle Chinese pronunciation of 京 as kjaeng , prior to a phonetic shift in the northern dialects to the modern pronunciation . Although Peking is no longer the common name for the city , some of the city 's older locations and facilities , such as Beijing Capital International Airport , with IATA Code PEK , and Peking University , still use the former romanization .
  Fact 1.0: Over the past 3,000 years, the city of Beijing has had numerous other names.
  Fact 1.1: The name Beijing means 'Northern Capital'.
  Fact 1.2: The name Beijing is made of the Chinese characters 北 (north) and 京 (capital).
  Fact 1.3: The name Beijing was applied to the city in 1403 during the Ming dynasty.
  Fact 1.4: The name Beijing was applied to distinguish the city from Nanjing, the 'Southern Capital'.
  Fact 1.5: The English spelling Beijing is based on the pinyin romanization of the two characters as pronounced in Standard Mandarin.
  Fact 1.6: The older English spelling Peking is the postal romanization of the same two characters as pronounced in Chinese dialects spoken in the southern port towns.
  Fact 1.7: The southern port towns were the first visited by European traders and missionaries.
  Fact 1.8: The Chinese dialects spoken in the southern port towns preserve the Middle Chinese pronunciation of 京 as kjaeng.
  Fact 1.9: That pronunciation of 京 as kjaeng comes before a phonetic shift in the northern dialects to the modern pronunciation.
  Fact 1.10: Peking is no longer the common name for the city.
  Fact 1.11: Some of the city's older locations and facilities still use the former romanization Peking.
  Fact 1.12: Beijing Capital International Airport, with IATA code PEK, still uses the former romanization.
  Fact 1.13: Peking University still uses the former romanization.

Retrieved items:
<item 1>
Beijing
And under the Hongwu Emperor 's feudal policies it was given to Zhu Di , one of his sons , who was created `` Prince of Yan '' . The early death of Zhu
Yuanzhang 's heir led to a succession struggle on his death , one that ended with the victory of Zhu Di and the declaration of the new Yongle era . Since his
harsh treatment of the Ming capital Yingtian ( modern Nanjing ) alienated many there , he established his fief as a new co-capital . The city of Beiping became
Beijing ( northern capital ) or Shuntian in 1403 . The construction of the new imperial residence , the Forbidden City , took from 1406 to 1420 ; this period
was also responsible for several other of the modern city 's major attractions , such as the Temple of Heaven and Tian'anmen . On 28 October 1420 , the city was
officially designated the capital of the Ming dynasty in the same year that the Forbidden City was completed . Beijing became the empire 's primary capital and
Yingtian , also called Nanjing ( southern capital ) , became the co-capital .
</item 1>

<item 2>
Beijing
( A 1425 order by Zhu Di 's son , the Hongxi Emperor , to return the primary capital to Nanjing was never carried out : he died , probably of a heart attack ,
the next month . He was buried , like almost every Ming emperor to follow him , in an elaborate necropolis to Beijing 's north . ) By the 15th century , Beijing
had essentially taken its current shape . The Ming city wall continued to serve until modern times , when it was pulled down and the 2nd Ring Road was built in
its place . It is generally believed that Beijing was the largest city in the world for most of the 15th , 16th , 17th , and 18th centuries . The first known
church was constructed by Catholics in 1652 at the former site of Matteo Ricci 's chapel ; the modern Nantang Cathedral was later built upon the same site . The
capture of Beijing by Li Zicheng 's peasant army in 1644 ended the dynasty , but he and his Shun court abandoned the city without a fight when the Manchu army
of Prince Dorgon arrived 40 days later .
</item 2>

<item 3>
Beijing
Retrieved 22 July 2009 . External links Find more aboutBeijingat Wikipedia 's sister projects Definitions from Wiktionary Media from Wikimedia Commons News from
Wikinews Quotations from Wikiquote Texts from Wikisource Textbooks from Wikibooks Travel guide from Wikivoyage Learning resources from Wikiversity Economic
profile for Beijing at HKTDC Visit Beijing Facebook Page Photograph of The approach to Peking -- outside the walls taken in 1890 by Sir Henry Norman Preceded by
Lin'an ( Song dynasty ) Capital of China ( as Dadu of Yuan ) 1264 -- 1368 Succeeded by Nanjing ( Ming dynasty ) Preceded by Nanjing ( Ming dynasty ) Capital of
China 1420 -- 1928 Succeeded by Nanjing ( ROC ) Preceded by Nanjing ( ROC ) Capital of the People 's Republic of China 1949 -- present Succeeded by present
capital Places adjacent to Beijing Zhangjiakou , Hebei Chengde , Hebei Chengde , Hebei Zhangjiakou , Hebei Beijing Langfang , Hebei Baoding , Hebei Langfang ,
</item 3>

<item 4>
Beijing
tɕíŋ ) ( listen ) ) , formerly romanized as Peking , is the capital of the People 's Republic of China , the world 's second most populous city proper , and
most populous capital city . The city , located in northern China , is governed as a direct - controlled municipality under the national government with 16
urban , suburban , and rural districts . Beijing Municipality is surrounded by Hebei Province with the exception of neighboring Tianjin Municipality to the
southeast ; together the three divisions form the Jingjinji metropolitan region and the national capital region of China . As a city combining both modern and
traditional architecture , Beijing is a megacity rich in history , exemplified in its global influence in politics , economy , education , history , culture ,
and technology . Beijing is the second largest Chinese city by urban population after Shanghai and is the nation 's political , cultural , and educational
center . It is home to the headquarters of most of China 's largest state - owned companies and is a major hub for the national highway , expressway , railway ,
and high - speed rail networks .
</item 4>

<item 5>
Beijing
In 1900 , the attempt by the `` Boxers '' to eradicate this presence , as well as Chinese Christian converts , led to Beijing 's reoccupation by foreign powers
. During the fighting , several important structures were destroyed , including the Hanlin Academy and the ( new ) Summer Palace . Republic of China A large
portrait of Chiang Kai - shek was displayed above Tiananmen Gate after WWII . The fomenters of the Xinhai Revolution of 1911 sought to replace Qing rule with a
republic and leaders like Sun Yat - sen originally intended to return the capital to Nanjing . After the Qing general Yuan Shikai forced the abdication of the
last Qing emperor and ensured the success of the revolution , the revolutionaries accepted him as president of the new Republic of China . Yuan maintained his
capital at Beijing and quickly consolidated power , declaring himself emperor in 1915 . His death less than a year later left China under the control of the
warlords commanding the regional armies . Following the success of the Kuomintang 's Northern Expedition , the capital was formally removed to Nanjing in 1928 .
</item 5>

<item 6>
Beijing
Towns within Beijing Municipality but outside the urban area include ( but are not limited to ) : Changping 昌平 Huairou 怀柔 Miyun 密云 Liangxiang 良 乡 Liulimiao 琉璃 庙
Tongzhou 通州 Yizhuang 亦庄 Tiantongyuan 天通苑 Beiyuan 北 苑 Xiaotangshan 小 汤山 Several place names in Beijing end with mén ( 门 ) , meaning `` gate '' , as they were the
locations of gates in the former Beijing city wall . Other place names end in cūn ( 村 ) , meaning `` village '' , as they were originally villages outside the
city wall . Neighborhoods This section contains embedded lists that may be poorly defined , unverified or indiscriminate . Please help to clean it up to meet
Wikipedia 's quality standards . Where appropriate , incorporate items into the main body of the article . ( October 2017 ) The Niujie Mosque is an important
historical attraction Main article : Neighborhoods in Beijing Neighborhoods may extend across multiple districts . Major neighborhoods in urban Beijing include
:
</item 6>

<item 7>
Beijing
Other well - known temple sites include the Dongyue Temple , Tanzhe Temple , Miaoying Temple , White Cloud Temple , Yonghe Temple , Fayuan Temple , Wanshou
Temple and Big Bell Temple . The city also has its own Confucius Temple , and a Guozijian or Imperial Academy . The Cathedral of the Immaculate Conception ,
built in 1605 , is the oldest Catholic church in Beijing . The Niujie Mosque is the oldest mosque in Beijing , with a history stretching back over a thousand
years . Inside the Forbidden City Beijing contains several well - preserved pagodas and stone pagodas , such as the towering Pagoda of Tianning Temple , which
was built during the Liao dynasty from 1100 to 1120 , and the Pagoda of Cishou Temple , which was built in 1576 during the Ming dynasty . Historically
noteworthy stone bridges include the 12th - century Lugou Bridge , the 17th - century Baliqiao bridge , and the 18th - century Jade Belt Bridge . The Beijing
Ancient Observatory displays pre-telescopic spheres dating back to the Ming and Qing dynasties .
</item 7>

<item 8>
Beijing
1 Towns 4.1. 2 Neighborhoods 4.2 Judiciary and procuracy 4.3 Diplomatic missions 5 Economy 5.1 Sector composition 5.2 Economic zones 6 Demographics 6.1
Metropolitan area 7 Culture 7.1 Places of interest 8 Religion 8.1 Chinese folk religion and Taoism 8.2 Buddhism 8.3 Islam 8.4 Christianity 9 Media 9.1
Television and radio 9.2 Press 10 Sports 10.1 Events 10.2 Venues 10.3 Clubs 11 Transportation 11.1 Rail and high - speed rail 11.2 Roads and expressways 11.3
Air 11.4 Public transit 11.5 Taxi 11.6 Bicycles 12 Defense and aerospace 13 Nature and wildlife 14 See also 15 References 16 Further reading 17 External links
Etymology See also : Names of Beijing Over the past 3,000 years , the city of Beijing has had numerous other names .
</item 8>

<item 9>
Beijing
In 938 , after the fall of the Tang , the Later Jin ceded the entire northern frontier to the Khitan Liao dynasty , which treated the city as Nanjing , or the
`` Southern Capital '' , one of four secondary capitals to complement its `` Supreme Capital '' , Shangjing ( modern Baarin Left Banner in Inner Mongolia ) .
Some of the oldest surviving structures in Beijing date to the Liao period , including the Tianning Pagoda . Miaoying Temple and its White Stupa in Dadu which
was built by Kublai Khan The Liao fell to the Jurchen Jin dynasty in 1122 , which gave the city to the Song dynasty and then retook it in 1125 during its
conquest of northern China . In 1153 , the Jurchen Jin made Beijing their `` Central Capital '' , or Zhongdu . The city was besieged by Genghis Khan 's invading
Mongolian army in 1213 and razed to the ground two years later .
</item 9>

<item 10>
Beijing
The city flowers are the Chinese rose and chrysanthemum . The city trees are the Chinese arborvitae , an evergreen in the cypress family and the Pagoda Tree ,
also called the Chinese scholar tree , a deciduous tree of the Fabaceae family . The oldest scholar tree in the city was planted in what is now Beihai Park
during the Tang dynasty , 1,300 years ago . See also Beijing portal China portal 2045 Peking -- the name of an asteroid Beijing city fortifications Historical
capitals of China Large Cities Climate Leadership Group List of hospitals in Beijing List of mayors of Beijing List of twin towns and sister cities in China
References ^ Jump up to : `` Township divisions '' . the Official Website of tGovernment . Retrieved 22 July 2009 . Jump up ^ `` Doing Business in China --
Survey '' . Ministry Of Commerce -- People 's Republic Of China . Archived from the original on 26 May 2014 . Retrieved 5 August 2013 . Jump up ^ Beijing
Municipal Bureau of Statistics and NBS Survey Office in Beijing . Beijing Bureau of Statistics . 25 January 2018 .
</item 10>

<item 11>
Beijing
1928 -- 1937 ; 1945 -- 1949 ) Literal meaning `` Northern Capital '' ( show ) Transcriptions Standard Mandarin Hanyu Pinyin Běijīng Bopomofo ㄅ ㄟ ˇ ㄐ ㄧ ㄥ Gwoyeu
Romatzyh Beeijing Wade -- Giles Pei - ching IPA ( pèi. tɕíŋ ) Wu Suzhounese Poh - cin Hakka Romanization Bet - gin Yue : Cantonese Yale Romanization Bākgìng or
Bākgīng IPA ( pɐ́k̚. kêŋ ) or ( pɐ́k̚. kéŋ ) Jyutping Bak1ging1 Southern Min Hokkien POJ Pak - kian Tâi - lô Pak - kiann Eastern Min Fuzhou BUC Báe̤k - gĭng
Beijing ( / beɪˈdʒɪŋ / ; Mandarin : ( pèi.
</item 11>

<item 12>
Beijing
11 % of the population of Beijing practices Buddhism . The Buddhist Association of China , the state 's supervisory organ overseeing all Buddhist institutions
in mainland China , is headquartered in the Guangji Temple , a temple founded over 800 years ago during the Jin dynasty ( 1115 -- 1234 ) in what is now
Fuchengmennei . The Beijing Buddhist Association along with the Buddhist Choir and Orchestra are based in the Guanghua Temple , which dates to the Yuan dynasty
over 700 years ago . The Buddhist Academy of China and its library are housed in the Fayuan Temple near Caishikou . The Fayuan Temple , which dates to the Tang
dynasty 1300 years ago , is the oldest temple in urban Beijing . The Tongjiao Temple inside Dongzhimen is the city 's only Buddhist nunnery . The West Yellow
Temple originally dates to the Liao dynasty . In 1651 , the temple was commissioned by the Qing Emperor Shunzhi to host the visit of the Fifth Dalai Lama to
Beijing . Since then , this temple has hosted the 13th Dalai Lama as well as the Sixth , Ninth and Tenth Panchen Lamas .
</item 12>

<item 13>
Beijing
The name Beijing , which means `` Northern Capital '' ( from the Chinese characters 北 for north and 京 for capital ) , was applied to the city in 1403 during the
Ming dynasty to distinguish the city from Nanjing ( the `` Southern Capital '' ) . The English spelling is based on the pinyin romanization of the two
characters as they are pronounced in Standard Mandarin . An older English spelling , Peking , is the postal romanization of the same two characters as they are
pronounced in Chinese dialects spoken in the southern port towns first visited by European traders and missionaries . Those dialects preserve the Middle Chinese
pronunciation of 京 as kjaeng , prior to a phonetic shift in the northern dialects to the modern pronunciation . Although Peking is no longer the common name for
the city , some of the city 's older locations and facilities , such as Beijing Capital International Airport , with IATA Code PEK , and Peking University ,
still use the former romanization . The single Chinese character abbreviation for Beijing is 京 , which appears on automobile license plates in the city . The
official Latin alphabet abbreviation for Beijing is `` BJ '' .
</item 13>

<item 14>
Beijing
The official Latin alphabet abbreviation for Beijing is `` BJ '' . History Main article : History of Beijing Early History The earliest traces of human
habitation in the Beijing municipality were found in the caves of Dragon Bone Hill near the village of Zhoukoudian in Fangshan District , where Peking Man lived
. Homo erectus fossils from the caves date to 230,000 to 250,000 years ago . Paleolithic Homo sapiens also lived there more recently , about 27,000 years ago .
Archaeologists have found neolithic settlements throughout the municipality , including in Wangfujing , located in downtown Beijing . The first walled city in
Beijing was Jicheng , the capital city of the state of Ji and was built in 1045 BC . Within modern Beijing , Jicheng was located around the present Guang'anmen
area in the south of Xicheng District . This settlement was later conquered by the state of Yan and made its capital . Early Imperial China The Tianning Pagoda
, built around 1120 during the Liao dynasty . After the First Emperor unified China , Jicheng became a prefectural capital for the region .
</item 14>

<item 15>
Beijing
On 1 October that year , Mao Zedong announced the creation of the People 's Republic of China from atop Tian'anmen . He restored the name of the city , as the
new capital , to Beijing , a decision that had been reached by the Chinese People 's Political Consultative Conference just a few days earlier . In the 1950s ,
the city began to expand beyond the old walled city and its surrounding neighborhoods , with heavy industries in the west and residential neighborhoods in the
north . Many areas of the Beijing city wall were torn down in the 1960s to make way for the construction of the Beijing Subway and the 2nd Ring Road . A scene
from the opening ceremonies of the 2008 Summer Olympic Games . During the Cultural Revolution from 1966 to 1976 , the Red Guard movement began in Beijing and
the city 's government fell victim to one of the first purges . By the fall of 1966 , all city schools were shut down and over a million Red Guards from across
the country gathered in Beijing for eight rallies in Tian'anmen Square with Mao .
</item 15>

<item 16>
Beijing
Hebei Beijing Langfang , Hebei Baoding , Hebei Langfang , Hebei Tianjin Articles related to Beijing ( hide ) Beijing History Politics Geography Toponym
Administration Districts Dongcheng Xicheng Chaoyang Haidian Fengtai Shijingshan Mentougou Fangshan Tongzhou Shunyi Changping Daxing Huairou Pinggu Miyun Yanqing
Defunct Chongwen Xuanwu Yanshan Other Administrative divisions Township - level divisions Economic and technological development zones Education List of
universities Peking University Tsinghua University Beijing Normal University Renmin University Transportation Ring roads Expressways Highways Subway Suburban
Railway Bus Airports : Capital International , Nanyuan , Daxing ( under construction ) Railway stations : Beijing West , Beijing , Beijing East , Beijing South
, Beijing North , Shahe ,
</item 16>

<item 17>
Beijing
In addition , other notable temples in Beijing include the Tanzhe Temple ( founded in the Jin dynasty ( 265 -- 420 ) is the oldest in the municipality ) ,
Tianning Temple ( oldest pagoda in the city ) , Miaoying Temple ( famed for Yuan - era white dagoba ) , the Wanshou Temple ( home to the Beijing Art Museum )
and Big Bell Temple . Buddhist temples in Beijing Badachu Bailin Temple Big Bell Temple Changchun Temple Cheng'en Temple Dahui Temple Dajue Temple Fahai Temple
Fayuan Temple Guanghua Temple Guangji Temple Hongluo Temple Jietai Temple Miaoying Temple Tanzhe Temple Temple of Azure Clouds Tianning Temple Wanshou Temple
Wofo Temple Xifeng Temple Yonghe Temple Yunju Temple Zhenjue Temple Zhihua Temple Islam Niujie Mosque Beijing has about 70 mosques recognized by the Islamic
Association of China , whose headquarters are located next to the Niujie Mosque , the oldest and most famous mosque in the city . The Niujie Mosque was founded
in 996 during the Liao dynasty and is frequently visited by Muslim dignitaries .
</item 17>

<item 18>
Beijing
On 28 June the same year , Beijing 's name was returned to Beiping ( written at the time as `` Peiping '' ) . On July 7 , 1937 , the 29th Army and the Japanese
army in China exchanged fire at the Marco Polo Bridge near the Wanping Fortress southwest of the city . The Marco Polo Bridge Incident triggered the Second Sino
- Japanese War , World War II as it is known in China . During the war , Beiping fell to Japan on 29 July 1937 and was made the seat of the Provisional
Government of the Republic of China , a puppet state that ruled the ethnic - Chinese portions of Japanese - occupied northern China . This government was later
merged into the larger Wang Jingwei government based in Nanjing . People 's Republic of China Mao Zedong proclaiming the establishment of the People 's Republic
of China in 1949 In the final phases of the Chinese Civil War , the People 's Liberation Army seized control of the city peacefully on 31 January 1949 in the
course of the Pingjin Campaign .
</item 18>

<item 19>
Beijing
Beijing - wikipedia Beijing Jump to : navigation , search `` Peking '' redirects here . For other uses , see Beijing ( disambiguation ) and Peking (
disambiguation ) . Beijing 北京 市 Municipality Beijing Municipality Clockwise from top : Beijing CBD skyline , Tiananmen , Temple of Heaven , National Center for
the Performing Arts , and Beijing National Stadium Location of Beijing Municipality within China Coordinates : 39 ° 55 ′ N 116 ° 23 ′ E ﻿ / ﻿ 39.917 ° N 116.383
° E ﻿ / 39.917 ; 116.383 Coordinates : 39 ° 55 ′ N 116 ° 23 ′ E ﻿ / ﻿ 39.917 ° N 116.383 ° E ﻿ / 39.917 ; 116.383 Country China Established date 1045 BCE ( Zhou
Dynasty ) Divisions - County - level - Township - level 16 districts 289 towns and villages Government Type Municipality Party Secretary Cai Qi Mayor Chen
Jining Congress Chairman Li Wei ( zh ) Conference Chairman Ji Lin Area Municipality 16,411 km ( 6,336 sq mi ) Land 16,
</item 19>

<item 20>
Beijing
Two generations later , Kublai Khan ordered the construction of Dadu ( or Daidu to the Mongols , commonly known as Khanbaliq ) , a new capital for his Yuan
dynasty to the northeast of the Zhongdu ruins . The construction took from 1264 to 1293 , but greatly enhanced the status of a city on the northern fringe of
China proper . The city was centered on the Drum Tower slightly to the north of modern Beijing and stretched from the present - day Chang'an Avenue to the
northern part of Line 10 subway . Remnants of the Yuan rammed earth wall still stand and are known as the Tucheng . Ming dynasty One of the corner towers of the
Forbidden City , which was built by Emperor Yongle in Ming dynasty . In 1368 , soon after declaring the new Hongwu era of the Ming dynasty , the rebel leader
Zhu Yuanzhang sent an army to Khanbaliq and conquered it . Since the Yuan continued to occupy Shangdu and Mongolia , however , Dadu was renamed to Beiping as
used to supply the military garrisons in the area .
</item 20>
=== END ITEM id=0203f991538df4bd ===

=== ITEM id=e2295e8859fafa16 ===
Gold sentences and facts:
Sentence 0: Queen Elizabeth II is the sovereign , and her heir apparent is her eldest son , Charles , Prince of Wales . Next in line after him is Prince William , Duke of Cambridge , the Prince of Wales 's elder son . Third in line is Prince George , the eldest child of the Duke of Cambridge , followed by his sister , Princess Charlotte and younger brother , Prince Louis . Sixth in line is Prince Henry of Wales , the younger son of the Prince of Wales . Any of the first six in line marrying without the sovereign 's consent would be disqualified from succession .
  Fact 0.0: Queen Elizabeth II is the sovereign.
  Fact 0.1: Charles, Prince of Wales, is the heir apparent to the sovereign, Queen Elizabeth II.
  Fact 0.2: Charles, Prince of Wales, is the eldest son of Queen Elizabeth II.
  Fact 0.3: Prince William, Duke of Cambridge, is next in line for succession after Charles, Prince of Wales.
  Fact 0.4: Prince William is the elder son of the Prince of Wales.
  Fact 0.5: Prince George is third in line for succession.
  Fact 0.6: Prince George is the eldest child of the Duke of Cambridge.
  Fact 0.7: Princess Charlotte follows Prince George in the line of succession.
  Fact 0.8: Princess Charlotte is the sister of Prince George.
  Fact 0.9: Prince Louis is the younger brother of Prince George.
  Fact 0.10: Prince Henry of Wales is sixth in line for succession.
  Fact 0.11: Prince Henry of Wales is the younger son of the Prince of Wales.
  Fact 0.12: Any of the first six in line to the throne who marries without the sovereign's consent would be disqualified from succession.

Retrieved items:
<item 1>
Succession to the British throne
Jane was also originally excluded on the premise that no woman could reign over England . Nonetheless , the will , which originally referred to Jane 's heirs -
male , was amended to refer to Jane and her heirs - male . Upon Edward VI 's death in 1553 , Jane was proclaimed Queen of England and Ireland . She was not
universally recognised and after nine days she was overthrown by the popular Mary . As Henry VIII 's will had been approved by an Act of Parliament in 1544 ,
Edward 's contravening will was unlawful and ignored . Mary was succeeded by her half - sister , Elizabeth , who broke with the precedents of many of her
predecessors , and refused to name an heir . Whilst previous monarchs ( including Henry VIII ) had specifically been granted authority to settle uncertain
successions in their wills , the Treasons Act 1571 asserted that Parliament had the right to settle disputes , and made it treason to deny Parliamentary
authority . Wary of threats from other possible heirs , Parliament further passed the Act of Association 1584 , which provided that any individual involved in
attempts to murder the Sovereign would be disqualified from succeeding .
</item 1>

<item 2>
Succession to the British throne
Treason ( edit ) Under the Treason Act 1702 and the Treason ( Ireland ) Act 1703 , it is treason to `` endeavour to deprive or hinder any person who shall be
the next in succession to the crown ... from succeeding ... to the imperial crown of this realm '' . Since the Crime and Disorder Act 1998 , the maximum penalty
has been life imprisonment . Accession ( edit ) The Accession Council normally meets in St James 's Palace to proclaim the new sovereign . In the Commonwealth
realms , upon the death of a sovereign , the heir apparent or heir presumptive succeeds to the throne immediately , with no need for confirmation or further
ceremony . Nevertheless , the Accession Council meets and decides upon the making of the accession proclamation , which by custom has for centuries been
ceremonially proclaimed in public places , in London , York , Edinburgh and other cities . The anniversary is observed throughout the sovereign 's reign as
Accession Day , including royal gun salutes in the United Kingdom . Formerly , a new sovereign proclaimed his or her own accession . But on the death of
Elizabeth I an Accession Council met to proclaim the accession of James I to the throne of England .
</item 2>

<item 3>
Edward VIII, who succeeded his father in January 1936, abdicated on 11 December after controversy over marrying Wallis Simpson, a divorcee. Parliament’s
Abdication Act removed him and any descendants from the succession. His brother became George VI immediately; Elizabeth II succeeded him in 1952. Edward died
childless in 1972. Commonwealth realms share the same monarch and agreed to maintain a common succession, though their laws differ.
</item 3>

<item 4>
The throne passes to Protestant, legitimate descendants of Sophia of Hanover under primogeniture; male preference applies only to those born before 28 October
2011. Adopted and out-of-wedlock children are ineligible, even if later legitimated. The 1772 Royal Marriages Act was repealed, but marriages voided under it
remain void for succession. Today, the first six in line need the sovereign’s consent to marry; without it, they and that marriage’s descendants are
disqualified.
</item 4>

<item 5>
The excerpt documents the British royal succession using official monarchy, Debrett’s and Whitaker’s lists, noting discrepancies over certain descendants. The
Perth Agreement took effect on 26 March 2015, restoring people excluded for marrying Catholics; confirmed Catholics remain excluded. A person among the next six
heirs needs the monarch’s consent to marry. Legitimacy Acts did not alter succession law; the 1936 abdication was governed by a separate Act.
</item 5>

<item 6>
Succession to the British throne
In February 1952 , on her accession , Elizabeth II was proclaimed as sovereign separately throughout her realms . In October 2011 , the heads of government of
all 16 realms agreed unanimously at a meeting held in Perth , Australia , to proposed changes to the royal succession laws that would see the order of
succession for people born after 28 October 2011 governed by absolute primogeniture -- wherein succession passes to an individual 's children according to birth
order , regardless of gender -- instead of male - preference primogeniture . They also agreed to lift a ban on those who marry Roman Catholics . The ban on
Catholics themselves was retained to ensure that the monarch would be in communion with the Church of England . The changes came into effect across the
Commonwealth realms on 26 March 2015 , after legislation was made according to each realm 's constitution . Following the changes coming into effect , the
positions of the first 27 in line remained unchanged , including Princess Anne and her children and grandchildren , until the birth of Princess Charlotte of
Cambridge on 2 May 2015 .
</item 6>

<item 7>
The British throne passes to legitimate Protestant descendants of Sophia of Hanover; Catholics remain excluded, though marrying a Catholic no longer
disqualifies an heir. Reforms agreed by the 16 Commonwealth realms took effect in 2015, ending male preference for those born after 28 October 2011 and
requiring sovereign consent for the first six heirs’ marriages. In April 2018, the first six were Charles, William, George, Charlotte, Louis and Harry.
Succession law evolved through Parliament,
</item 7>

<item 8>
Succession to the British throne
The first to be affected by the changes , on the day they came into effect in March , were the children of Lady Davina Lewis -- her son Tāne ( born 2012 ) and
her daughter Senna ( born 2010 ) -- who were reversed in the order of succession , becoming 29th and 28th in line respectively . Current rules ( edit ) The Bill
of Rights and the Act of Settlement ( restated by the Acts of Union ) still govern succession to the throne . They were amended in the United Kingdom by the
Succession to the Crown Act 2013 , which was passed mainly `` to make succession to the Crown not depend on gender '' and `` to make provision about Royal
Marriages '' ( according to its long title ) , thereby implementing the Perth Agreement in the UK and in those realms that , by their laws , have as their
monarch automatically whoever is monarch of the UK . Other realms passed their own legislation . Anyone ineligible to succeed is treated as if they were `` dead
'' . That individual 's descendants are not also disqualified , unless they are personally ineligible .
</item 8>

<item 9>
Succession to the British throne
Succession to the British throne - wikipedia Succession to the British throne This is the latest accepted revision , reviewed on 27 April 2018 . Jump to :
navigation , search The Sovereign 's Throne in the House of Lords , from which the speech is delivered at State Openings of Parliament Succession to the British
throne is determined by descent , gender ( for people born before October 2011 ) , legitimacy , and religion . Under common law , the Crown is inherited by a
sovereign 's children or by a childless sovereign 's nearest collateral line . The Bill of Rights 1689 and the Act of Settlement 1701 , restrict succession to
the throne to the legitimate Protestant descendants of Sophia of Hanover that are in `` communion with the Church of England '' . Spouses of Roman Catholics
were disqualified from 1689 until the law was amended in 2015 . Protestant descendants of those excluded for being Roman Catholics are eligible . Queen
Elizabeth II is the sovereign , and her heir apparent is her eldest son , Charles , Prince of Wales . Next in line after him is Prince William , Duke of
Cambridge , the Prince of Wales 's elder son .
</item 9>

<item 10>
Succession to the British throne
Edward died childless in 1972 . Edward 's abdication was `` a demise of the Crown '' ( in the words of the Act ) , and the Duke of York , his brother who was
then next in the line , immediately succeeded to the throne and to its `` rights , privileges , and dignities '' , taking the regnal name George VI . He in turn
was succeeded in 1952 by his own elder daughter , Elizabeth II . By that time the monarch of the United Kingdom no longer reigned in the greater part of Ireland
( which had become a republic in 1949 ) , but was the monarch of a number of independent sovereign states ( Commonwealth realms ) . Commonwealth realms ( edit )
Further information : Perth Agreement Elizabeth II at her coronation in 1953 , passing to the left of the Coronation Chair Each of the Commonwealth realms has
the same person as monarch and , to maintain that arrangement , they have agreed to continue the same line of succession ; some realms do so through domestic
succession laws , while others stipulate whoever is monarch of the United Kingdom will also be monarch of that realm .
</item 10>

<item 11>
Succession to the British throne
1 Stuarts 2.3. 2 Hanoverians and Windsors 2.4 Commonwealth realms 3 Current rules 3.1 Marriages 3.2 Religion 3.3 Treason 4 Accession 5 See also 6 Notes 7
References 8 Sources 9 External links Current line of succession ( edit ) First six in line from 23 April 2018 1 . The Prince of Wales 2 . The Duke of Cambridge
3 . Prince George of Cambridge 4 . Princess Charlotte of Cambridge 5 . Prince Louis of Cambridge 6 . Prince Henry of Wales No official , complete version of the
line of succession is currently maintained . The exact number , in remoter collateral lines , of the persons who would be eligible is uncertain . In 2001
genealogist William Addams Reitwiesner compiled a list of 4,973 living descendants of the Electress Sophia in order of succession , but did so disregarding
Roman Catholic status . When updated in January 2011 , the number was more than five thousand .
</item 11>

<item 12>
Succession to the British throne
After Mary II died in 1694 , her husband continued to reign alone until his own death in 1702 . The line of succession provided for by the Bill of Rights was
almost at an end ; William and Mary never had any children , and Princess Anne 's children had all died . Therefore , Parliament passed the Act of Settlement .
The Act maintained the provision of the Bill of Rights whereby William would be succeeded by Princess Anne and her descendants , and thereafter by his own
descendants from future marriages . The Act , however , declared that they would be followed by James I & VI 's granddaughter Sophia , Electress Dowager of
Hanover ( the daughter of James 's daughter Elizabeth Stuart ) , and her heirs . As under the Bill of Rights , non-Protestants and those who married Roman
Catholics were excluded . Electress Sophia of Hanover ( 1630 -- 1714 ) Upon William 's death , Anne became Queen of England , Scotland and Ireland . Because the
Parliament of England settled on Sophia as Anne 's heir - presumptive without consulting Scottish leaders , the Estates of Scotland retaliated by passing the
Scottish Act of Security .
</item 12>

<item 13>
Elizabeth II was proclaimed sovereign separately in each realm in 1952. In 2011, the 16 realms agreed to introduce gender-neutral succession for those born
after 28 October 2011 and permit heirs to marry Catholics, while retaining the requirement that the monarch be Protestant and in communion with the Church of
England. The reforms took effect on 26 March 2015; the first 27 positions remained unchanged until Princess Charlotte’s birth. Accession proclamations follow
precedent dating to James
</item 13>

<item 14>
Succession to the British throne
3 : `` A person who ( when the person marries ) is one of the 6 persons next in the line of succession to the Crown must obtain the consent of Her Majesty
before marrying . '' Jump up ^ Most sources , including Whitaker 's Almanack , exclude her as a confirmed Catholic , but Debrett 's includes her in line . Jump
up ^ Albert and Leopold Windsor were listed on The Official Website of the British Monarchy until 2015 and in the 2013 edition of Whitaker 's Almanack as
following Estella Taylor ( b 2004 ) and eligible to succeed ; MSN News , Debrett 's and Whitaker 's Almanack 2015 lists them after Lady Amelia Windsor and
before Lady Helen Taylor . They were baptised as Catholics , and are not listed in line in editions of Whitaker 's earlier than 2012 . Jump up ^ Neither the
Legitimacy Act 1926 nor the Legitimacy Act 1959 changed the Law of Succession . Jump up ^ Per the His Majesty 's Declaration of Abdication Act 1936 .
</item 14>

<item 15>
Succession to the British throne
A coronation is not necessary for a sovereign to reign ; for example , Edward VIII was never crowned , yet during his short reign was the undoubted king . See
also ( edit ) Biography portal Royalty portal United Kingdom portal Accession Declaration Act 1910 Alternative successions of the English crown British prince
British princess Family tree of the British royal family Jacobite succession List of descendants of George V List of heirs to the British throne List of heirs
to the English throne List of heirs of Scotland List of monarchs in the British Isles Patrilineal descent of Elizabeth II Posthumous birth Royal Succession Act
2013 ( New Zealand ) Royal Succession Bills and Acts Succession to the Crown Act 2013 ( United Kingdom ) Succession to the Crown Act 2015 ( Australia )
Succession to the Throne Act , 2013 ( Canada ) Perth Agreement 2011 and other articles , linked directly or indirectly -- Wikipedia book Notes ( edit ) Jump up
^ Succession to the Crown Act 2013 , s .
</item 15>

<item 16>
Succession to the British throne
Though the two remained illegitimate , an Act of Parliament passed in 1544 allowed reinserting them , providing further `` that the King should and might give ,
will , limit , assign , appoint or dispose the said imperial Crown and the other premises ... by letters patent or last will in writing . '' Mary and Elizabeth
, under Henry VIII 's will , were to be followed by descendants of the King 's deceased sister Mary Tudor , Duchess of Suffolk ( he however excluded his niece
Frances Brandon , Duchess of Suffolk ) . This will also excluded from the succession the descendants of Henry 's eldest sister Margaret Tudor , who were the
rulers of Scotland . Queen Elizabeth I enthroned in Parliament When Henry VIII died in 1547 , the young Edward succeeded him , becoming Edward VI . Edward VI
was the first Protestant Sovereign to succeed to the rule of England . He attempted to divert the course of succession in his will to prevent his Catholic half
- sister , Mary , from inheriting the throne . He excluded Mary and Elizabeth , settling on the Duchess of Suffolk 's daughter , Lady Jane Grey . Jane was also
originally excluded on the premise that no woman could reign over England .
</item 16>

<item 17>
British succession traditionally passes by descent to legitimate heirs, with pre-October 2011 births favoring males over sisters. The Bill of Rights (1689) and
Act of Settlement (1701) limit eligibility to Protestant descendants of Sophia of Hanover in communion with the Church of England. In 2015, rules disqualifying
people merely for marrying Roman Catholics were amended; Catholic converts remain excluded. In the article’s 2018 account, Elizabeth II was sovereign, followed
by her eldest son
</item 17>

<item 18>
Under the 1702 and 1703 Treason Acts, attempting to prevent the next heir from succeeding is treason, punishable by life imprisonment since 1998. In
Commonwealth realms, succession occurs immediately upon the sovereign’s death. The Accession Council then proclaims the new monarch, traditionally in public
places including London, York and Edinburgh. Accession Day is observed throughout the reign, with royal gun salutes in the UK. James I’s accession was notably
proclaimed by a council after Elizabeth I’s
</item 18>

<item 19>
Succession to the British throne
This exclusion is not affected by changes subsequent to the Perth Agreement . History ( edit ) This section needs additional citations for verification . Please
help improve this article by adding citations to reliable sources . Unsourced material may be challenged and removed . ( May 2015 ) ( Learn how and when to
remove this template message ) The current succession law in the United Kingdom evolved from succession law in both England and Scotland . Originally in both
countries , there were no fixed rules governing succession to the throne . The individual could have relied on inheritance , statute , election ( by Parliament
or by another body ) , nomination ( by a reigning sovereign in his or her will ) , conquest or prescription ( de facto possession of the Crown ) . It was often
unclear which of these bases should take precedence ; often , the outcome depended not on the legal strength of the claims , but on the political or military
power of the claimants . However , over time , the default rule became male primogeniture : later monarchs coming to the throne by exception to this rule went
to great lengths to explain and justify going against these rules , and to prove their rivals illegitimate . Eventually , Parliament asserted control of
succession .
</item 19>

<item 20>
Succession to the British throne
Each of those countries has the same person as monarch and the same order of succession . In 2011 , the prime ministers of the realms agreed unanimously to
adopt a common approach to amending the rules on the succession to their respective Crowns so that absolute primogeniture would apply for persons born after the
date of the agreement , instead of male - preference primogeniture , and the ban on marriages to Roman Catholics would be lifted , but the monarch would still
need to be in communion with the Church of England . After the necessary legislation had been enacted in accordance with each realm 's constitution , the
changes took effect on 26 March 2015 . Contents ( hide ) 1 Current line of succession 2 History 2.1 England 2.2 Scotland 2.3 After the union of the crowns 2.3.
1 Stuarts 2.3.
</item 20>
=== END ITEM id=e2295e8859fafa16 ===

=== ITEM id=e3e85465c75cccad ===
Gold sentences and facts:
Sentence 0: Midland F1 Racing (also known as MF1 Racing) was a Formula One constructor and racing team.
  Fact 0.0: Midland F1 Racing was a Formula One constructor.
  Fact 0.1: Midland F1 Racing was a racing team.
  Fact 0.2: Midland F1 Racing is also known as MF1 Racing.
Sentence 1:  In 2007, the team competed as Spyker F1, and in 2008 was sold to Indian businessman Vijay Mallya and was renamed Force India F1.
  Fact 1.0: In 2007, the team competed as Spyker F1.
  Fact 1.1: In 2008, the team was sold to Indian businessman Vijay Mallya.
  Fact 1.2: In 2008, the team was renamed Force India F1.
Sentence 2: The Spyker F1 Team, known as the Etihad Aldar Spyker F1 Team for sponsorship reasons was a Formula One team that competed in the 2007 Formula One World Championship, and was created by Spyker Cars after their buyout of the short-lived Midland F1 (formerly Jordan Grand Prix) team.
  Fact 2.0: The Spyker F1 Team was known as the Etihad Aldar Spyker F1 Team for sponsorship reasons.
  Fact 2.1: The Spyker F1 Team was a Formula One team.
  Fact 2.2: The Spyker F1 Team competed in the 2007 Formula One World Championship.
  Fact 2.3: The Spyker F1 Team was created by Spyker Cars after their buyout of the short-lived Midland F1 team.
  Fact 2.4: Midland F1 was formerly known as Jordan Grand Prix.

Retrieved items:
<item 1>
Marussia F1
The Marussia F1 Team (subsequently Manor Marussia F1 Team) was an Anglo-Russian Formula One racing team and constructor which was based in Banbury, Oxfordshire
in the United Kingdom.

 The team was operated by Manor Motorsport (formerly Marussia Manor Racing), which was previously a subsidiary of Marussia Motors, a now defunct sports car
manufacturer which was based in Moscow.

 The team originally started racing in under the "Virgin Racing" name; the following year Virgin adopted Marussia as a title sponsor becoming "Marussia Virgin
Racing" until being fully rebranded as the "Marussia F1 Team" for .
</item 1>

<item 2>
1999 British Grand Prix
The 1999 British Grand Prix was a Formula One motor race held on 11 July 1999 at the Silverstone Circuit near Silverstone, England.

 It was the eighth race of the 1999 Formula One season.

 The 60-lap race was won by McLaren driver David Coulthard after he started from third position.

 Eddie Irvine finished second for the Ferrari team and Williams driver Ralf Schumacher came in third.
</item 2>

<item 3>
Spyker F8-VII
The Spyker F8-VII (subsequently known as the Force India VJM01) was a Formula One car, constructed by Spyker F1 that competed in the 2007 Formula One World
Championship.

 A "B Specification" car named the Spyker F8-VIIB was launched at the Italian Grand Prix and used for the remainder of the 2007 season.

 The engine of Spyker F8-VII car was Ferrari 056 despite the team opted for 2006-spec engine due to cost reasons.

 For the 2008 World Championship, Force India used a slightly modified version of the F8-VIIB, called the Force India VJM01 named after team owners Vijay
Mallya, Jan Mol and Michiel Mol.

 The VJM01 used 2007-spec Ferrari 056 engines instead of 2008-spec.

 The F8-VII was the only car constructed by Spyker F1 in their own right after their take-over from the struggling Midland F1 team part way through 2006.
</item 3>

<item 4>
2012–13 Midlands football leagues (levels 9–10)
The 2012–13 Midland Football Alliance season is the 19th in the history of Midland Football Alliance a football competition in England.

 The 2012–13 Midland Football Combination season (known as the 2012–13 Athium Midland Football Combination for sponsorship reasons) is the 76th in the history
of Midland Football Combination a football competition in England and feeder to the Midland Football Alliance.

 The 2012–13 West Midlands (Regional) League season is the 113th in the history of the West Midlands (Regional) League.

 It is also a feeder league to the Midland Football Alliance.
</item 4>

<item 5>
Jordan 194
The Jordan 194 was a Formula One car for the 1994 season.

 The number 14 seat was taken by Rubens Barrichello and the number 15 seat was taken by Eddie Irvine.

 Kelvin Burt was named as test driver, but his mileage in the car was limited.

 The engine was a Hart 1035 3.5 V10, a developed version of the engine which had proved promising in 1993.

 The team's main sponsor was Sasol, with additional financial support coming from Arisco, the Irish government and other smaller sponsors.

 With driver aids such as traction control and active suspension banned for the 1994 season, the car used a conventional semi-automatic gearbox and pushrod
double wishbone suspension.

 The simpler technical regulations of 1994 seemed to benefit Jordan and the 194 recaptured the level of performance seen in the team's debut season, 1991.

 Indeed, the cut-down airbox and drooping front wing of the 194 recalled the design features of the 1991 car.
</item 5>

<item 6>
Black Country Rangers F.C.
Black Country Rangers Football Club is a football club based in Rowley Regis in the West Midlands.

 They are currently members of the West Midlands (Regional) League Premier Division and play at the Beeches in Cradley, groundsharing with Cradley Town.
</item 6>

<item 7>
Jaguar R2
The Jaguar R2 was the car with which the Jaguar team competed in the Formula One season.

 It was driven by Eddie Irvine, who was in his second year with the team, and Luciano Burti, who had deputised for Irvine at the 2000 Austrian Grand Prix.

 However, the Brazilian was replaced by Pedro de la Rosa after only four Grands Prix.
</item 7>

<item 8>
Jordan 195
The Jordan 195 was a Formula One car for the 1995 season.

 The number 14 seat was taken by Rubens Barrichello and the number 15 seat was taken by Eddie Irvine.

 The team never employed a test driver.

 The engine was a Peugeot A10 3.0 V10.

 The team's main sponsor was Total.
</item 8>

<item 9>
M7 Aerospace
M7 Aerospace LP is an aerospace company with its headquarters on the property of San Antonio International Airport in Uptown San Antonio, Texas, United States.
</item 9>

<item 10>
1999 Japanese Grand Prix
The 1999 Japanese Grand Prix (formally the XXV Fuji Television Japanese Grand Prix) was a Formula One motor race held on 31 October 1999 at the Suzuka
International Racing Course in Suzuka, Japan.

 It was the sixteenth and final round of the 1999 Formula One season.

 The 53-lap race was won by McLaren driver Mika Häkkinen after starting from second position.

 Michael Schumacher finished second in a Ferrari with team-mate Eddie Irvine finishing third.

 Häkkinen's victory confirmed him as 1999 Drivers' Champion.

 Ferrari were also confirmed as Constructors' Champions.
</item 10>

<item 11>
2013–14 Midlands football leagues (levels 9–10)
The 2013–14 Midland Football Alliance season was the 20th and final in the history of Midland Football Alliance, a football competition in England.

 The 2013–14 Midland Football Combination season (known as the 2013–14 Athium Midland Football Combination for sponsorship reasons) was the 77th and final in
the history of Midland Football Combination and it was a feeder to the Midland Football Alliance.

 The 2013–14 West Midlands (Regional) League season was the 114th in the history of the West Midlands (Regional) League.

 It was also a feeder league to the Midland Football Alliance.

 At the end of the season the Midland Alliance and the Midland Combination merged to form the Midland Football League.
</item 11>

<item 12>
Midland F1 Racing
Midland F1 Racing (also known as MF1 Racing) was a Formula One constructor and racing team.

 It competed in the 2006 Formula One season with drivers Christijan Albers and Tiago Monteiro.

 The team was created by the renaming of Jordan Grand Prix after its purchase by Canadian businessman, and owner of the Midland Group, Alex Shnaider.

 The team was registered as the first Russian Formula One team, reflecting Shnaider's roots, although it continued to be based in the United Kingdom, at
Jordan's Silverstone factory.

 Towards the end of the 2006 season, the team was sold to Spyker Cars N.V.; the team raced in its last three Grands Prix under the official name "Spyker MF1
Racing".

 In 2007, the team competed as Spyker F1, and in 2008 was sold to Indian businessman Vijay Mallya and was renamed Force India F1.
</item 12>

<item 13>
2005 Chinese Grand Prix
The 2005 Chinese Grand Prix was the final Formula One motor race of the 2005 Formula One season which took place on 16 October 2005 at the Shanghai
International Circuit.

 This was the second Chinese Grand Prix to be held since the event's 2004 inception.

 The race was won by the new World Champion, Renault's Fernando Alonso.

 McLaren driver Kimi Räikkönen was four seconds behind in second position, a reflection of their season long duel for the championship.

 Toyota driver Ralf Schumacher was third.

 Renault won the Constructors' Championship at this race; they had led McLaren by two points before the start of the race.

 This was the final race for Antônio Pizzonia, the Minardi and Jordan teams, although both teams continued into 2006 under different names (Scuderia Toro Rosso
and Midland F1 Racing respectively).

 This was also last win for a car equipped with a 6-speed gearbox and with a V10 engine.
</item 13>

<item 14>
F1 2000 (video game)
F1 2000 is a racing video game based on the 2000 Formula One season, developed by EA Sports and released for the PlayStation and Microsoft Windows formats.

 "F1 2000" was the last Visual Sciences F1 racing game to appear on the "PlayStation".

 With an official FIA Formula One license, it includes the full 2000 world championship season, including the new Indianapolis circuit and the Jaguar Racing
team.

 A rival game, "F1 Championship Season 2000", was released on December 23, 2000 for PC, PlayStation, PlayStation 2, Macintosh and Game Boy Color.
</item 14>

<item 15>
2001–02 Volvo Ocean Race
The 2001–02 Volvo Ocean Race was the eighth edition of the around-the-world sailing event Volvo Ocean Race, and the first under the name Volvo Ocean Race.

 For the 2001–02 the sponsorship of the race was taken over by Volvo and Volvo Cars.

 The race was renamed the Volvo Ocean Race.

 Stopovers were added in Germany, France, and Sweden being the Volvo's three biggest car markets in Europe.

 In addition the points system had been modified significantly in an effort to keep the race competitive until the final leg.

 The previous "points" race having been effectively won two full legs before the final gun.
</item 15>

<item 16>
Spyker F1
The Spyker F1 Team, known as the Etihad Aldar Spyker F1 Team for sponsorship reasons was a Formula One team that competed in the 2007 Formula One World
Championship, and was created by Spyker Cars after their buyout of the short-lived Midland F1 (formerly Jordan Grand Prix) team.

 The change to the Spyker name was accompanied by a switch in racing livery from the red and white previously used by Midland, to an orange and silver
scheme—already seen on the Spyker Spyder GT2-R—orange being the national colour and the auto racing colour of the Netherlands.

 At the end of the 2007 season the team was sold and renamed Force India.
</item 16>

<item 17>
2001 Monaco Grand Prix
The 2001 Monaco Grand Prix (formally the LIX Grand Prix de Monaco) was a Formula One motor race held at the Circuit de Monaco on 27 May 2001.

 It was the seventh race of the 2001 Formula One season.

 The 78-lap race was won by Michael Schumacher driving for the Ferrari team.

 Rubens Barrichello finished second in the other Ferrari with Eddie Irvine third for the Jaguar team.

 Schumacher's win was his fourth of season, and Irvine's third place was the first podium position for the Jaguar team.
</item 17>

<item 18>
Speedway Motorsports
Speedway Motorsports, Inc. (SMI) is an American corporation that owns and manages racing facilities that host NASCAR, IndyCar Series, NHRA, World of Outlaws and
other motor racing series.

 The company's headquarters are located at Charlotte Motor Speedway, in the suburbs of Charlotte, NC.

 SMI owns nine racing facilities with a combined seating capacity of approximately 885,000.

 In addition to operating racetracks, SMI owns Performance Racing Network (PRN), U.S. Legends Cars International, and co-owns Motorsports Authentics.
</item 18>

<item 19>
Jaguar R3
The Jaguar R3 is a Formula One racing car with which Jaguar Racing competed in the 2002 Formula One season.

 The car was launched on January 4, 2002.

 It was driven by Eddie Irvine and Pedro de la Rosa, both retained from 2001.
</item 19>

<item 20>
Simtek
Simtek (Simulation Technology) was an engineering consultancy firm and Formula One racing team.

 The Formula One (F1) engineering consultancy arm, Simtek Research, was founded in 1989 by Max Mosley and Nick Wirth.

 It originally was involved in many areas of Formula One, including wind tunnel construction and chassis building for third parties.

 Simtek Grand Prix, the racing team, launched in 1993 and competed in the 1994 and 1995 seasons achieving a best result of ninth place.

 With large debts and a lack of sponsorship money, Simtek went into voluntary liquidation in June 1995.
</item 20>
=== END ITEM id=e3e85465c75cccad ===
