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

This file has 4 items.

=== ITEM id=5a25334eedcfac4e ===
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
On 1 October that year , Mao Zedong announced the creation of the People 's Republic of China from atop Tian'anmen . He restored the name of the city , as the
new capital , to Beijing , a decision that had been reached by the Chinese People 's Political Consultative Conference just a few days earlier . In the 1950s ,
the city began to expand beyond the old walled city and its surrounding neighborhoods , with heavy industries in the west and residential neighborhoods in the
north . Many areas of the Beijing city wall were torn down in the 1960s to make way for the construction of the Beijing Subway and the 2nd Ring Road . A scene
from the opening ceremonies of the 2008 Summer Olympic Games . During the Cultural Revolution from 1966 to 1976 , the Red Guard movement began in Beijing and
the city 's government fell victim to one of the first purges . By the fall of 1966 , all city schools were shut down and over a million Red Guards from across
the country gathered in Beijing for eight rallies in Tian'anmen Square with Mao .
</item 1>

<item 2>
Beijing
Two generations later , Kublai Khan ordered the construction of Dadu ( or Daidu to the Mongols , commonly known as Khanbaliq ) , a new capital for his Yuan
dynasty to the northeast of the Zhongdu ruins . The construction took from 1264 to 1293 , but greatly enhanced the status of a city on the northern fringe of
China proper . The city was centered on the Drum Tower slightly to the north of modern Beijing and stretched from the present - day Chang'an Avenue to the
northern part of Line 10 subway . Remnants of the Yuan rammed earth wall still stand and are known as the Tucheng . Ming dynasty One of the corner towers of the
Forbidden City , which was built by Emperor Yongle in Ming dynasty . In 1368 , soon after declaring the new Hongwu era of the Ming dynasty , the rebel leader
Zhu Yuanzhang sent an army to Khanbaliq and conquered it . Since the Yuan continued to occupy Shangdu and Mongolia , however , Dadu was renamed to Beiping as
used to supply the military garrisons in the area .
</item 2>

<item 3>
Beijing
Beijing - wikipedia Beijing Jump to : navigation , search `` Peking '' redirects here . For other uses , see Beijing ( disambiguation ) and Peking (
disambiguation ) . Beijing 北京 市 Municipality Beijing Municipality Clockwise from top : Beijing CBD skyline , Tiananmen , Temple of Heaven , National Center for
the Performing Arts , and Beijing National Stadium Location of Beijing Municipality within China Coordinates : 39 ° 55 ′ N 116 ° 23 ′ E ﻿ / ﻿ 39.917 ° N 116.383
° E ﻿ / 39.917 ; 116.383 Coordinates : 39 ° 55 ′ N 116 ° 23 ′ E ﻿ / ﻿ 39.917 ° N 116.383 ° E ﻿ / 39.917 ; 116.383 Country China Established date 1045 BCE ( Zhou
Dynasty ) Divisions - County - level - Township - level 16 districts 289 towns and villages Government Type Municipality Party Secretary Cai Qi Mayor Chen
Jining Congress Chairman Li Wei ( zh ) Conference Chairman Ji Lin Area Municipality 16,411 km ( 6,336 sq mi ) Land 16,
</item 3>

<item 4>
Beijing
On 28 June the same year , Beijing 's name was returned to Beiping ( written at the time as `` Peiping '' ) . On July 7 , 1937 , the 29th Army and the Japanese
army in China exchanged fire at the Marco Polo Bridge near the Wanping Fortress southwest of the city . The Marco Polo Bridge Incident triggered the Second Sino
- Japanese War , World War II as it is known in China . During the war , Beiping fell to Japan on 29 July 1937 and was made the seat of the Provisional
Government of the Republic of China , a puppet state that ruled the ethnic - Chinese portions of Japanese - occupied northern China . This government was later
merged into the larger Wang Jingwei government based in Nanjing . People 's Republic of China Mao Zedong proclaiming the establishment of the People 's Republic
of China in 1949 In the final phases of the Chinese Civil War , the People 's Liberation Army seized control of the city peacefully on 31 January 1949 in the
course of the Pingjin Campaign .
</item 4>

<item 5>
Beijing
tɕíŋ ) ( listen ) ) , formerly romanized as Peking , is the capital of the People 's Republic of China , the world 's second most populous city proper , and
most populous capital city . The city , located in northern China , is governed as a direct - controlled municipality under the national government with 16
urban , suburban , and rural districts . Beijing Municipality is surrounded by Hebei Province with the exception of neighboring Tianjin Municipality to the
southeast ; together the three divisions form the Jingjinji metropolitan region and the national capital region of China . As a city combining both modern and
traditional architecture , Beijing is a megacity rich in history , exemplified in its global influence in politics , economy , education , history , culture ,
and technology . Beijing is the second largest Chinese city by urban population after Shanghai and is the nation 's political , cultural , and educational
center . It is home to the headquarters of most of China 's largest state - owned companies and is a major hub for the national highway , expressway , railway ,
and high - speed rail networks .
</item 5>

<item 6>
Beijing
11 % of the population of Beijing practices Buddhism . The Buddhist Association of China , the state 's supervisory organ overseeing all Buddhist institutions
in mainland China , is headquartered in the Guangji Temple , a temple founded over 800 years ago during the Jin dynasty ( 1115 -- 1234 ) in what is now
Fuchengmennei . The Beijing Buddhist Association along with the Buddhist Choir and Orchestra are based in the Guanghua Temple , which dates to the Yuan dynasty
over 700 years ago . The Buddhist Academy of China and its library are housed in the Fayuan Temple near Caishikou . The Fayuan Temple , which dates to the Tang
dynasty 1300 years ago , is the oldest temple in urban Beijing . The Tongjiao Temple inside Dongzhimen is the city 's only Buddhist nunnery . The West Yellow
Temple originally dates to the Liao dynasty . In 1651 , the temple was commissioned by the Qing Emperor Shunzhi to host the visit of the Fifth Dalai Lama to
Beijing . Since then , this temple has hosted the 13th Dalai Lama as well as the Sixth , Ninth and Tenth Panchen Lamas .
</item 6>

<item 7>
Beijing
1928 -- 1937 ; 1945 -- 1949 ) Literal meaning `` Northern Capital '' ( show ) Transcriptions Standard Mandarin Hanyu Pinyin Běijīng Bopomofo ㄅ ㄟ ˇ ㄐ ㄧ ㄥ Gwoyeu
Romatzyh Beeijing Wade -- Giles Pei - ching IPA ( pèi. tɕíŋ ) Wu Suzhounese Poh - cin Hakka Romanization Bet - gin Yue : Cantonese Yale Romanization Bākgìng or
Bākgīng IPA ( pɐ́k̚. kêŋ ) or ( pɐ́k̚. kéŋ ) Jyutping Bak1ging1 Southern Min Hokkien POJ Pak - kian Tâi - lô Pak - kiann Eastern Min Fuzhou BUC Báe̤k - gĭng
Beijing ( / beɪˈdʒɪŋ / ; Mandarin : ( pèi.
</item 7>

<item 8>
Beijing
( A 1425 order by Zhu Di 's son , the Hongxi Emperor , to return the primary capital to Nanjing was never carried out : he died , probably of a heart attack ,
the next month . He was buried , like almost every Ming emperor to follow him , in an elaborate necropolis to Beijing 's north . ) By the 15th century , Beijing
had essentially taken its current shape . The Ming city wall continued to serve until modern times , when it was pulled down and the 2nd Ring Road was built in
its place . It is generally believed that Beijing was the largest city in the world for most of the 15th , 16th , 17th , and 18th centuries . The first known
church was constructed by Catholics in 1652 at the former site of Matteo Ricci 's chapel ; the modern Nantang Cathedral was later built upon the same site . The
capture of Beijing by Li Zicheng 's peasant army in 1644 ended the dynasty , but he and his Shun court abandoned the city without a fight when the Manchu army
of Prince Dorgon arrived 40 days later .
</item 8>

<item 9>
Beijing
7 % HDI ( 2014 ) 0.869 ( 1st ) -- very high License plate prefixes 京 A , C , E , F , H , J , K , L , M , N , P , Q , Y 京 B ( taxis ) 京 G ( outside urban area )
京 O , D ( police and authorities ) Abbreviation BJ / 京 ( jīng ) City trees Chinese arborvitae ( Platycladus orientalis ) Pagoda tree ( Sophora japonica ) City
flowers China rose ( Rosa chinensis ) Chrysanthemum ( Chrysanthemum morifolium ) Website Beijing Official Website International - eBeijing.gov.cn ( in English )
首都 之 窗 - 北京 市 政务 门户 网站 ( in Chinese ) Beijing `` Běijīng '' in regular Chinese characters Chinese 北京 Hanyu Pinyin Běijīng Postal Peking Peiping ( 1368 -- 1403 ;
1928 -- 1937 ;
</item 9>

<item 10>
Beijing
And under the Hongwu Emperor 's feudal policies it was given to Zhu Di , one of his sons , who was created `` Prince of Yan '' . The early death of Zhu
Yuanzhang 's heir led to a succession struggle on his death , one that ended with the victory of Zhu Di and the declaration of the new Yongle era . Since his
harsh treatment of the Ming capital Yingtian ( modern Nanjing ) alienated many there , he established his fief as a new co-capital . The city of Beiping became
Beijing ( northern capital ) or Shuntian in 1403 . The construction of the new imperial residence , the Forbidden City , took from 1406 to 1420 ; this period
was also responsible for several other of the modern city 's major attractions , such as the Temple of Heaven and Tian'anmen . On 28 October 1420 , the city was
officially designated the capital of the Ming dynasty in the same year that the Forbidden City was completed . Beijing became the empire 's primary capital and
Yingtian , also called Nanjing ( southern capital ) , became the co-capital .
</item 10>

<item 11>
Beijing
1 Towns 4.1. 2 Neighborhoods 4.2 Judiciary and procuracy 4.3 Diplomatic missions 5 Economy 5.1 Sector composition 5.2 Economic zones 6 Demographics 6.1
Metropolitan area 7 Culture 7.1 Places of interest 8 Religion 8.1 Chinese folk religion and Taoism 8.2 Buddhism 8.3 Islam 8.4 Christianity 9 Media 9.1
Television and radio 9.2 Press 10 Sports 10.1 Events 10.2 Venues 10.3 Clubs 11 Transportation 11.1 Rail and high - speed rail 11.2 Roads and expressways 11.3
Air 11.4 Public transit 11.5 Taxi 11.6 Bicycles 12 Defense and aerospace 13 Nature and wildlife 14 See also 15 References 16 Further reading 17 External links
Etymology See also : Names of Beijing Over the past 3,000 years , the city of Beijing has had numerous other names .
</item 11>

<item 12>
Beijing
The name Beijing , which means `` Northern Capital '' ( from the Chinese characters 北 for north and 京 for capital ) , was applied to the city in 1403 during the
Ming dynasty to distinguish the city from Nanjing ( the `` Southern Capital '' ) . The English spelling is based on the pinyin romanization of the two
characters as they are pronounced in Standard Mandarin . An older English spelling , Peking , is the postal romanization of the same two characters as they are
pronounced in Chinese dialects spoken in the southern port towns first visited by European traders and missionaries . Those dialects preserve the Middle Chinese
pronunciation of 京 as kjaeng , prior to a phonetic shift in the northern dialects to the modern pronunciation . Although Peking is no longer the common name for
the city , some of the city 's older locations and facilities , such as Beijing Capital International Airport , with IATA Code PEK , and Peking University ,
still use the former romanization . The single Chinese character abbreviation for Beijing is 京 , which appears on automobile license plates in the city . The
official Latin alphabet abbreviation for Beijing is `` BJ '' .
</item 12>

<item 13>
Beijing
In 938 , after the fall of the Tang , the Later Jin ceded the entire northern frontier to the Khitan Liao dynasty , which treated the city as Nanjing , or the
`` Southern Capital '' , one of four secondary capitals to complement its `` Supreme Capital '' , Shangjing ( modern Baarin Left Banner in Inner Mongolia ) .
Some of the oldest surviving structures in Beijing date to the Liao period , including the Tianning Pagoda . Miaoying Temple and its White Stupa in Dadu which
was built by Kublai Khan The Liao fell to the Jurchen Jin dynasty in 1122 , which gave the city to the Song dynasty and then retook it in 1125 during its
conquest of northern China . In 1153 , the Jurchen Jin made Beijing their `` Central Capital '' , or Zhongdu . The city was besieged by Genghis Khan 's invading
Mongolian army in 1213 and razed to the ground two years later .
</item 13>

<item 14>
Beijing
Other well - known temple sites include the Dongyue Temple , Tanzhe Temple , Miaoying Temple , White Cloud Temple , Yonghe Temple , Fayuan Temple , Wanshou
Temple and Big Bell Temple . The city also has its own Confucius Temple , and a Guozijian or Imperial Academy . The Cathedral of the Immaculate Conception ,
built in 1605 , is the oldest Catholic church in Beijing . The Niujie Mosque is the oldest mosque in Beijing , with a history stretching back over a thousand
years . Inside the Forbidden City Beijing contains several well - preserved pagodas and stone pagodas , such as the towering Pagoda of Tianning Temple , which
was built during the Liao dynasty from 1100 to 1120 , and the Pagoda of Cishou Temple , which was built in 1576 during the Ming dynasty . Historically
noteworthy stone bridges include the 12th - century Lugou Bridge , the 17th - century Baliqiao bridge , and the 18th - century Jade Belt Bridge . The Beijing
Ancient Observatory displays pre-telescopic spheres dating back to the Ming and Qing dynasties .
</item 14>

<item 15>
Beijing
The city flowers are the Chinese rose and chrysanthemum . The city trees are the Chinese arborvitae , an evergreen in the cypress family and the Pagoda Tree ,
also called the Chinese scholar tree , a deciduous tree of the Fabaceae family . The oldest scholar tree in the city was planted in what is now Beihai Park
during the Tang dynasty , 1,300 years ago . See also Beijing portal China portal 2045 Peking -- the name of an asteroid Beijing city fortifications Historical
capitals of China Large Cities Climate Leadership Group List of hospitals in Beijing List of mayors of Beijing List of twin towns and sister cities in China
References ^ Jump up to : `` Township divisions '' . the Official Website of tGovernment . Retrieved 22 July 2009 . Jump up ^ `` Doing Business in China --
Survey '' . Ministry Of Commerce -- People 's Republic Of China . Archived from the original on 26 May 2014 . Retrieved 5 August 2013 . Jump up ^ Beijing
Municipal Bureau of Statistics and NBS Survey Office in Beijing . Beijing Bureau of Statistics . 25 January 2018 .
</item 15>

<item 16>
Beijing
Retrieved 22 July 2009 . External links Find more aboutBeijingat Wikipedia 's sister projects Definitions from Wiktionary Media from Wikimedia Commons News from
Wikinews Quotations from Wikiquote Texts from Wikisource Textbooks from Wikibooks Travel guide from Wikivoyage Learning resources from Wikiversity Economic
profile for Beijing at HKTDC Visit Beijing Facebook Page Photograph of The approach to Peking -- outside the walls taken in 1890 by Sir Henry Norman Preceded by
Lin'an ( Song dynasty ) Capital of China ( as Dadu of Yuan ) 1264 -- 1368 Succeeded by Nanjing ( Ming dynasty ) Preceded by Nanjing ( Ming dynasty ) Capital of
China 1420 -- 1928 Succeeded by Nanjing ( ROC ) Preceded by Nanjing ( ROC ) Capital of the People 's Republic of China 1949 -- present Succeeded by present
capital Places adjacent to Beijing Zhangjiakou , Hebei Chengde , Hebei Chengde , Hebei Zhangjiakou , Hebei Beijing Langfang , Hebei Baoding , Hebei Langfang ,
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
Hebei Beijing Langfang , Hebei Baoding , Hebei Langfang , Hebei Tianjin Articles related to Beijing ( hide ) Beijing History Politics Geography Toponym
Administration Districts Dongcheng Xicheng Chaoyang Haidian Fengtai Shijingshan Mentougou Fangshan Tongzhou Shunyi Changping Daxing Huairou Pinggu Miyun Yanqing
Defunct Chongwen Xuanwu Yanshan Other Administrative divisions Township - level divisions Economic and technological development zones Education List of
universities Peking University Tsinghua University Beijing Normal University Renmin University Transportation Ring roads Expressways Highways Subway Suburban
Railway Bus Airports : Capital International , Nanyuan , Daxing ( under construction ) Railway stations : Beijing West , Beijing , Beijing East , Beijing South
, Beijing North , Shahe ,
</item 18>

<item 19>
Beijing
After the First Emperor unified China , Jicheng became a prefectural capital for the region . During the Three Kingdoms period , it was held by Gongsun Zan and
Yuan Shao before falling to Cao Cao 's Wei Kingdom . The AD 3rd - century Western Jin demoted the town , placing the prefectural seat in neighboring Zhuozhou .
During the Sixteen Kingdoms period when northern China was conquered and divided by the Wu Hu , Jicheng was briefly the capital of the Xianbei Former Yan
Kingdom . After China was reunified during the Sui dynasty , Jicheng , also known as Zhuojun , became the northern terminus of the Grand Canal . Under the Tang
dynasty , Jicheng as Youzhou , served as a military frontier command center . During the An - Shi Rebellion and again amidst the turmoil of the late Tang ,
local military commanders founded their own short - lived Yan dynasties and called the city Yanjing , or the `` Yan Capital . '' Also in the Tang dynasty , the
city 's name Jicheng was replaced by Youzhou or Yanjing .
</item 19>

<item 20>
Beijing
The official Latin alphabet abbreviation for Beijing is `` BJ '' . History Main article : History of Beijing Early History The earliest traces of human
habitation in the Beijing municipality were found in the caves of Dragon Bone Hill near the village of Zhoukoudian in Fangshan District , where Peking Man lived
. Homo erectus fossils from the caves date to 230,000 to 250,000 years ago . Paleolithic Homo sapiens also lived there more recently , about 27,000 years ago .
Archaeologists have found neolithic settlements throughout the municipality , including in Wangfujing , located in downtown Beijing . The first walled city in
Beijing was Jicheng , the capital city of the state of Ji and was built in 1045 BC . Within modern Beijing , Jicheng was located around the present Guang'anmen
area in the south of Xicheng District . This settlement was later conquered by the state of Yan and made its capital . Early Imperial China The Tianning Pagoda
, built around 1120 during the Liao dynasty . After the First Emperor unified China , Jicheng became a prefectural capital for the region .
</item 20>
=== END ITEM id=5a25334eedcfac4e ===

=== ITEM id=9e181c68f9d9ba1e ===
Gold sentences and facts:
Sentence 0: Grantley Jonathan "Grant" Nicholas (born 12 November 1967) is a Welsh musician, best known as the lead singer and lead guitarist of the rock band Feeder.
  Fact 0.0: Grantley Jonathan "Grant" Nicholas was born on 12 November 1967.
  Fact 0.1: Grant Nicholas is a Welsh musician.
  Fact 0.2: Grant Nicholas is best known as the lead singer of the rock band Feeder.
  Fact 0.3: Grant Nicholas is best known as the lead guitarist of the rock band Feeder.
Sentence 1: Danny Shirley (born August 12, 1956) is an American country music singer.
  Fact 1.0: Danny Shirley was born on August 12, 1956.
  Fact 1.1: Danny Shirley is an American country music singer.

Retrieved items:
<item 1>
Fayard Nicholas
Fayard Antonio Nicholas (October 20, 1914 – January 24, 2006) was an American choreographer, dancer and actor.

 He and his younger brother Harold Nicholas made up the Nicholas Brothers tap-dance duo, who starred in the MGM musicals "An All-Colored Vaudeville Show"
(1935), "Stormy Weather" (1943), "The Pirate" (1948), and "Hard Four" (2007).

 The Nicholas brothers also starred in the 20th Century-Fox musicals "Down Argentine Way" (1940), "Sun Valley Serenade" (1941), and "Orchestra Wives" (1942).
</item 1>

<item 2>
Zachary Throne
As a singer, Zachary has sung on many TV and radio jingles.

 He provided the singing voice for the character, "Mark Winkle" on the television series, "California Dreams" as well as the singing voice for the character,
"Greg Brady" in the films, "The Brady Bunch Movie" and "A Very Brady Sequel".

 Currently, he resides in Las Vegas, Nevada where he performs in many shows.

 From 2012-2014, he was the lead singer/lead guitar player/bass player for the Sin City Sinners, a group that also featured former Faster Pussycat guitarist and
co-founder Brent Muscat as well as Slash bass player, Todd Kerns.

 .

 With the group, he recorded two albums, "DIVEBAR Days Revisited" and "A Sinners Christmas 2", both released in 2013.
</item 2>

<item 3>
Grant Nicholas
Grantley Jonathan "Grant" Nicholas (born 12 November 1967) is a Welsh musician, best known as the lead singer and lead guitarist of the rock band Feeder.
</item 3>

<item 4>
Terry Ray (actor)
He wrote and starred in two more shows at the Dorothy Chandler Pavilion, one co-starring Amanda Bynes and the other Hilary Duff.

<br><br>Terry is also the voice of the "Gaydar Gun", a spinoff toy from the film Gaydar.
</item 4>

<item 5>
Confederate Railroad
Confederate Railroad is an American country rock–Southern rock band founded in 1987 in Marietta, Georgia, by Danny Shirley (lead vocals, rhythm guitar), Michael
Lamb (lead guitar), Mark Dufresne (drums), Chris McDaniel (keyboards), Warren "Gates" Nichols (steel guitar) and Wayne Secrest (bass guitar).

 After serving as a backing band for outlaw country acts David Allan Coe and Johnny Paycheck, the band signed to a recording contract with Atlantic Records,
releasing their self-titled debut album that year.

 In the 1990s, they released four more albums for Atlantic.
</item 5>

<item 6>
Diamond Rio
Diamond Rio is an American country and Christian country music band.

 The band was founded in 1982 as an attraction for the Opryland USA theme park in Nashville, Tennessee, and was originally known as the Grizzly River Boys, then
the Tennessee River Boys.

 It was founded by Matt Davenport, Danny Gregg, and Ty Herndon, the last of whom became a solo artist in the mid-1990s.

 After undergoing several membership changes in its initial years, the band has consisted of the same six members since 1989: Marty Roe (lead vocals, rhythm
guitar), Gene Johnson (mandolin, guitar, fiddle, tenor vocals), Jimmy Olander (lead guitar, Dobro, banjo), Brian Prout (drums), Dan Truman (keyboards, organ,
synthesizer), and Dana Williams (bass guitar, baritone vocals).
</item 6>

<item 7>
Don't Stop Believing (TV series)
Don't Stop Believing is a British television talent show that aired on Channel 5 in summer 2010.

 It was inspired by the musical comedy-drama "Glee", which airs in the United States on the Fox network.

 The series featured live shows in which musical performance groups competed against each other, with viewers voting on the winner.

 Solo singers were also sought to join a group to represent the United Kingdom on the American glee club circuit.

 The show was hosted by Emma Bunton, and judged by Anastacia, Duncan James, Tamzin Outhwaite and Charles "Chucky" Klapow.

 The programme was shown in simulcast on Irish TV channel 3e and repeated a week later on parent channel TV3 Ireland.

 The show was not renewed for a second series due to low ratings.
</item 7>

<item 8>
Tony Hiller
Anthony Toby "Tony" Hiller (born 30 July 1927) is a British songwriter.

 He began his musical career as a member of the song and dance duo The Hiller Brothers, sharing the stage with his brother Irving.

 The Hiller Brothers appeared with many artists of the time including Alma Cogan, Tommy Cooper, Val Doonican, Matt Monro, The Shadows, Bernard Manning, Kathy
Kirby, Roger Whittaker, Rip Taylor, Gene Vincent, Lance Percival, Tessie O'Shea, Frank Ifield, Deep River Boys, The Dallas Boys, Clark Brothers, Paul Melba and
Ray Burns.
</item 8>

<item 9>
Raindancer
Raindancer was an electroacoustic rock band formed in Newport, Wales in the early 1990s.

 The band featured Grant Nicholas and Jon Lee, who later became founding members of Feeder.
</item 9>

<item 10>
Shirley Clarke
Shirley Clarke (October 2, 1919 – September 23, 1997) was an American experimental and independent filmmaker.

 She was also a director and editor to many famous works.
</item 10>

<item 11>
Yorktown Heights (album)
Yorktown Heights was the only solo album by Feeder frontman Grant Nicholas.

 The album was released on 11 August 2014 in the United Kingdom and recorded during 2013, being a year after Nicholas announced at Feeder's final show of 2012
at the Brixton Academy that the band would be taking a break.

 It was with the first airplay of ""Soul Mates"" on the BBC Radio 2 show "The Dermot O'Leary Show" on 31 May 2014, that Grant's solo career made its radio
debut.
</item 11>

<item 12>
American Hi-Fi
American Hi-Fi is an American rock band formed in Boston in 1998.

 The band consists of lead vocalist/rhythm guitarist Stacy Jones, lead guitarist Jamie Arentzen, bassist/backing vocalist Drew Parsons, and drummer Brian Nolan.

 Prior to the group's formation, Stacy Jones was well known for being a drummer in the successful alternative rock bands Veruca Salt and Letters to Cleo.

 American Hi-Fi has a close relationship with Miley Cyrus, whose band shares two members with American Hi-Fi.

 The group has a mixed musical style that includes influences from pop punk, alternative rock, and power pop.
</item 12>

<item 13>
Nat and Alex Wolff
Nat and Alex Wolff are an American pop music duo from New York, New York, consisting of brothers Nat and Alex Wolff.

 The siblings are known for their work on the Nickelodeon television series "The Naked Brothers Band", which was created and produced by their mother, actress
Polly Draper.

 It was adapted from the mockumentary film that Draper wrote and directed.

 The duo's initial teen pop boy band called "The Naked Brothers Band" was depicted as part of its participation in their Nickelodeon series that aired from 2007
to 2009.

 They have released four full-length albums and have been nominated for several awards.
</item 13>

<item 14>
Nicholas Hytner
Sir Nicholas Robert Hytner (born 7 May 1956) is an English theatre director, film director, and film producer.

 He was previously the Artistic Director of London's National Theatre.

 His major successes while director include "Miss Saigon", "The History Boys" and "One Man, Two Guvnors".
</item 14>

<item 15>
Danny Shirley
Danny Shirley (born August 12, 1956) is an American country music singer.

 He is best known as the lead singer of the country rock band Confederate Railroad, a role he has held since its formation in 1987.
</item 15>

<item 16>
The Shins
The Shins are an American indie rock band from Albuquerque, New Mexico, formed in 1996.

 The band's current lineup consists of James Mercer (vocals, guitar, songwriter), Jon Sortland (drums), Mark Watrous (guitar), Casey Foubert (guitar), Yuuki
Matthews (bass), and Patti King (keyboards).

 The band is based in Portland, Oregon.
</item 16>

<item 17>
Chad Gilbert
Chad Everett Gilbert (born March 9, 1981) is an American musician and record producer.

 He is a founding member of the rock band New Found Glory, for whom he plays lead guitar, composes music and provides backing vocals.

 He was also the lead vocalist for New Found Glory's now-defunct side-project, International Superheroes of Hardcore.

 Additionally, Gilbert was the vocalist for the hardcore punk band Shai Hulud between 1995 and 1998, and he rejoined the band in 2012.
</item 17>

<item 18>
Doug Grean
Doug Grean is an American record producer, audio engineer, guitarist, based in Los Angeles.

 He has worked with artists Sheryl Crow, Ricki Lee Jones, Glen Campbell, Scott Weiland, Slash, Velvet Revolver, Stone Temple Pilots, The Crystal Method, Tim
McGraw, Cyndi Lauper, Annabella Lwin (Bow Wow Wow), Corey Glover (Living Color), Camp Freddy, DJ Hurricane and John Taylor (Duran Duran).

 Grean was formerly the lead guitarist and touring musical director for Scott Weiland and the Wildabouts.

 Some of Grean's television appearances with Weiland include: VH1 Legends, Last Call with Carson Daly, The Tonight Show with Jay Leno, and the Grammy awards
with Velvet Revolver as keyboardist, performing "All Across the Universe" with Stevie Wonder, Norah Jones, Bono, Steven Tyler, Brian Wilson, and Alison Krauss.
</item 18>

<item 19>
Dan Clark
Daniel Gregory Clark (born 3 July 1976 in Bromley, London) is an English actor, comedian, writer, director, and singer.

 He is best known for playing Don Danbury on the BBC Three sitcom "How Not to Live Your Life", which he also wrote, co-produced, and sometimes directed.

 He has been a regular on the British comedy scene as both a sketch and stand-up comedian.
</item 19>

<item 20>
Nicholas Mele
Nicholas Mele is an actor who has starred in many movies and on television.

 His first movie role was in the 1976 movie "The Ritz".

 Other movie roles include "Some Kind of Hero" (1982) and "Young Doctors in Love" (1982).

 His most well-known film role was in the 1988 hit horror movie "" as Dennis Johnson.

 A year later, he reprised his role in the hit sequel "".

 His most recent movie is the 2003 film "The Great Gabble".
</item 20>
=== END ITEM id=9e181c68f9d9ba1e ===

=== ITEM id=d119bf6c9289902f ===
Gold sentences and facts:
Sentence 0: The Philadelphia Eagles are a professional American football franchise based in Philadelphia , Pennsylvania . The Eagles compete in the National Football League ( NFL ) as a member club of the league 's National Football Conference ( NFC ) East division . They are Super Bowl champions , having won Super Bowl LII , their fourth NFL title , after winning in 1948 , 1949 , and 1960 .
  Fact 0.0: The Philadelphia Eagles are a professional American football franchise.
  Fact 0.1: The Philadelphia Eagles are based in Philadelphia, Pennsylvania.
  Fact 0.2: The Philadelphia Eagles compete in the National Football League (NFL).
  Fact 0.3: The Philadelphia Eagles are a member club of the league's National Football Conference (NFC) East division.
  Fact 0.4: The Philadelphia Eagles are Super Bowl champions.
  Fact 0.5: The Philadelphia Eagles won Super Bowl LII.
  Fact 0.6: Super Bowl LII was the Eagles' fourth NFL title.
  Fact 0.7: The Eagles had won NFL titles in 1948, 1949, and 1960 before Super Bowl LII.
Sentence 1: Philadelphia Eagles Current season Established July 8 , 1933 ; 84 years ago ( July 8 , 1933 ) First season : 1933 Play in Lincoln Financial Field Philadelphia , Pennsylvania Headquartered in the NovaCare Complex Philadelphia , Pennsylvania Logo Wordmark League / conference affiliations National Football League ( 1933 -- present ) Eastern Division ( 1933 -- 1949 ) American Conference ( 1950 -- 1952 ) Eastern Conference ( 1953 -- 1969 ) Capitol Division ( 1967 -- 1969 ) National Football Conference ( 1970 -- present ) NFC East ( 1970 -- present ) Current uniform Team colors Midnight green , Silver , Black , White Fight song Fly , Eagles Fly Mascot Swoop Personnel Owner ( s ) Jeffrey Lurie Christina Weiss Lurie Chairman Jeffrey Lurie CEO Jeffrey Lurie President Don Smolenski General manager Howie Roseman Head coach Doug Pederson Team history Philadelphia Eagles ( 1933 -- 1942 ; 1944 -- present ) Phil - Pitt `` Steagles '' ( 1943 ) Team nicknames The Birds Championships League championships ( 4 ) NFL championships ( pre-1970 AFL -- NFL merger ) ( 3 ) 1948 , 1949 , 1960 Super Bowl championships ( 1 ) 2017 ( LII ) Conference championships ( 4 ) NFL Eastern : 1960 NFC : 1980 , 2004 , 2017 Division championships ( 13 ) NFL East : 1947 , 1948 , 1949 NFC East : 1980 , 1988 , 2001 , 2002 , 2003 , 2004 , 2006 , 2010 , 2013 , 2017 Playoff appearances ( 25 ) NFL : 1947 , 1948 , 1949 , 1960 , 1978 , 1979 , 1980 , 1981 , 1988 , 1989 , 1990 , 1992 , 1995 , 1996 , 2000 , 2001 , 2002 , 2003 , 2004 , 2006 , 2008 , 2009 , 2010 , 2013 , 2017 Home fields Baker Bowl ( 1933 -- 1935 ) Philadelphia Municipal Stadium ( 1936 -- 1939 , 1941 ) Connie Mack Stadium ( 1940 , 1942 -- 1957 ) Franklin Field ( 1958 -- 1970 ) Veterans Stadium ( 1971 -- 2002 ) Lincoln Financial Field ( 2003 -- present )
  Fact 1.0: The Philadelphia Eagles were established on July 8, 1933.
  Fact 1.1: The Eagles' first season was 1933.
  Fact 1.2: The Eagles play at Lincoln Financial Field in Philadelphia, Pennsylvania.
  Fact 1.3: The Eagles are headquartered in the NovaCare Complex in Philadelphia, Pennsylvania.
  Fact 1.4: The Eagles' team colors are midnight green, silver, black, and white.
  Fact 1.5: The Eagles' fight song is 'Fly, Eagles Fly'.
  Fact 1.6: The Eagles' mascot is Swoop.
  Fact 1.7: The Eagles are owned by Jeffrey Lurie and Christina Weiss Lurie.
  Fact 1.8: Jeffrey Lurie is the chairman of the Eagles.
  Fact 1.9: Jeffrey Lurie is the CEO of the Eagles.
  Fact 1.10: Don Smolenski is the president of the Eagles.
  Fact 1.11: Howie Roseman is the general manager of the Eagles.
  Fact 1.12: Doug Pederson is the head coach of the Eagles.
  Fact 1.13: The Eagles are nicknamed The Birds.
  Fact 1.14: The Eagles have been in the National Football League since 1933.
  Fact 1.15: The Eagles were in the Eastern Division from 1933 to 1949.
  Fact 1.16: The Eagles were in the American Conference from 1950 to 1952.
  Fact 1.17: The Eagles were in the Eastern Conference from 1953 to 1969.
  Fact 1.18: The Eagles were in the Capitol Division from 1967 to 1969.
  Fact 1.19: The Eagles have been in the National Football Conference since 1970.
  Fact 1.20: The Eagles have been in the NFC East since 1970.
  Fact 1.21: The Philadelphia Eagles team existed from 1933 to 1942 and from 1944 to the present.
  Fact 1.22: The Phil-Pitt 'Steagles' team existed in 1943.
  Fact 1.23: The Eagles have won 4 league championships.
  Fact 1.24: The Eagles have won 3 NFL championships before the AFL-NFL merger.
  Fact 1.25: The Eagles won NFL championships in 1948, 1949, and 1960.
  Fact 1.26: The Eagles have won 1 Super Bowl championship.
  Fact 1.27: The Eagles won Super Bowl LII in 2017.
  Fact 1.28: The Eagles have won 4 conference championships.
  Fact 1.29: The Eagles won the NFL Eastern conference championship in 1960.
  Fact 1.30: The Eagles won NFC conference championships in 1980, 2004, and 2017.
  Fact 1.31: The Eagles have won 13 division championships.
  Fact 1.32: The Eagles won NFL East division championships in 1947, 1948, and 1949.
  Fact 1.33: The Eagles won NFC East division championships in 1980, 1988, 2001, 2002, 2003, 2004, 2006, 2010, 2013, and 2017.
  Fact 1.34: The Eagles have made 25 playoff appearances.
  Fact 1.35: The Eagles made NFL playoff appearances in 1947, 1948, 1949, 1960, 1978, 1979, 1980, 1981, 1988, 1989, 1990, 1992, 1995, 1996, 2000, 2001, 2002, 2003, 2004, 2006, 2008, 2009, 2010, 2013, and 2017.
  Fact 1.36: The Eagles played home games at Baker Bowl from 1933 to 1935.
  Fact 1.37: The Eagles played home games at Philadelphia Municipal Stadium in 1936 to 1939 and in 1941.
  Fact 1.38: The Eagles played home games at Connie Mack Stadium in 1940 and from 1942 to 1957.
  Fact 1.39: The Eagles played home games at Franklin Field from 1958 to 1970.
  Fact 1.40: The Eagles played home games at Veterans Stadium from 1971 to 2002.
  Fact 1.41: The Eagles have played home games at Lincoln Financial Field since 2003.

Retrieved items:
<item 1>
Super Bowl XXXIX
( 1960 -- 1969 ) Seasons ( 58 ) 1960 1961 1962 1963 1964 1965 1966 1967 1968 1969 1970 1971 1972 1973 1976 1977 1978 1979 1980 1981 1982 1984 1985 1986 1988
1989 1990 1991 1992 1993 1994 1995 1997 1998 1999 2000 2001 2002 2003 2005 2006 2007 2008 2009 2011 2012 2013 2014 2015 2016 2017 2018 Championship seasons in
bold Philadelphia Eagles Founded in 1933 Based and headquartered in Philadelphia , Pennsylvania Franchise Franchise History Seasons Coaches Quarterbacks Players
Stadiums Baker Bowl Philadelphia Municipal Stadium Connie Mack Stadium Franklin Field Veterans Stadium Lincoln Financial Field Culture Fly , Eagles Fly Swoop
Curse of Billy Penn The Lombardi Curse Invincible Philadelphia Sports Hall of Fame Matt Guokas Sr . Dan Baker Cheerleaders
</item 1>

<item 2>
Philadelphia Eagles
In 2003 , they won the NFC first seed , but Westbrook went down in Week 17 , culminating in a loss to the Carolina Panthers in their 3rd straight NFC
Championship . 2004 season and Super Bowl XXXIX In 2004 , the Philadelphia Eagles had their best season since 1960 , going 13 -- 1 before resting their starters
and losing their next 2 , clinching the 1st seed for the second year in a row . McNabb set career highs , completing 64 % of his passes for 3,875 yards , though
he did n't play all 16 games . McNabb became the first quarterback ever to throw more than 30 touchdowns and fewer than 10 interceptions in a season . His
success could be attributed to the fact that he had a reliable receiver , Terrell Owens , who got 1,200 yards and 14 touchdowns in 14 games . After beating the
Vikings and Falcons the Eagles advanced to Super Bowl XXXIX , where they dueled the New England Patriots .
</item 2>

<item 3>
Super Bowl XXXIX
For the Eagles , with the loss , the city of Philadelphia would not see its first championship since the 76ers swept the 1983 NBA Finals until the next time
their city 's teams played for a championship , when the Phillies won the 2008 World Series . The Eagles did not return to the Super Bowl until 2017 , also with
a 13 - 3 record , and defeating the Falcons and Vikings in the playoffs . The Eagles and the Patriots met again in Super Bowl LII , following the 2017 season ,
with the Eagles taking their revenge 41 -- 33 . This is the last time that a team has won back - to - back Super Bowls , with the Patriots losing their second
playoff game a year later and then , for the next eight years , every team either losing their first playoff game or missing them altogether . The streak was
broken in 2014 when the Seahawks defeated the Panthers and ultimately advanced to the Super Bowl , only to lose to a Patriots goal line stand .
</item 3>

<item 4>
The Eagles sought their first NFL title since 1960 and Philadelphia’s first championship since 1983, while aiming to break the city’s six-championship losing
streak during presidential inauguration years. Fox televised Super Bowl XXXIX with Joe Buck, Cris Collinsworth and Troy Aikman; Pam Oliver and Chris Myers
reported from the sidelines. It was Collinsworth’s final Fox NFL broadcast. Pregame performers included the Black Eyed Peas, Earth, Wind & Fire, Charlie
Daniels, John
</item 4>

<item 5>
New England (14–2) defeated Philadelphia (13–3) 24–21 in Super Bowl XXXIX, earning consecutive titles and its third championship in four years. After a 14–14
tie through three quarters, Corey Dillon’s touchdown and Adam Vinatieri’s field goal put the Patriots ahead. Donovan McNabb’s late touchdown pass to Greg Lewis
narrowed the gap, but Philadelphia’s comeback fell short. New England forced four turnovers; MVP Deion Branch had 133 yards and a
</item 5>

<item 6>
Super Bowl XXXIX
The Eagles were trying to win their first NFL title since 1960 and the first championship for the city of Philadelphia since Moses Malone 's `` fo ' , fi ' , fo
' '' during the 76ers run to the 1983 NBA Championship . With President George W. Bush being inaugurated for a second time in January , the Eagles were also
trying to end a losing streak -- teams in the city of Philadelphia had lost six straight championships during presidential inauguration years , beginning with
the 76ers loss in 1977 . The streak included the Eagles in Super Bowl XV in 1981 . 1989 was not included in that streak , but 1977 , 1981 , 1985 ( Flyers ) ,
1993 ( Phillies ) , 1997 ( Flyers ) , and 2001 ( 76ers ) were . Television and entertainment ( edit ) The game was televised in the United States by Fox , with
play - by - play announcer Joe Buck and color commentators Cris Collinsworth and Troy Aikman . Pam Oliver ( Patriots sideline ) and Chris Myers ( Eagles
sideline ) served as sideline reporters .
</item 6>

<item 7>
In Super Bowl XXXIX, New England led Philadelphia 24–14 late after Adam Vinatieri’s 22-yard field goal. Donovan McNabb’s next drive ended in an interception by
Tedy Bruschi. The Eagles later drove 79 yards in 13 plays, but Tom Brady ran out the clock. The Patriots won 24–21 on February 6, 2005, securing their third
Super Bowl title in four years.
</item 7>

<item 8>
The Philadelphia Eagles’ history features notable moments including the Fog Bowl, “4th and 26,” the Philly Special, and Super Bowl XXXIX. Their rivals include
the Cowboys, Giants, Redskins, and Steelers. They have 13 division, four conference, and four league championships, including Super Bowl LII in 2017. Retired
numbers include 5, 15, 20, 40, 44, 60, 70, 92, and 99. They
</item 8>

<item 9>
Founded in 1933, the Philadelphia Eagles play in the NFC East at Lincoln Financial Field. They have won four championships (1948, 1949, 1960 and Super Bowl
LII), made 25 playoff appearances, and boast rivalries with the Giants, Cowboys, Washington and Steelers. Known for intensely loyal fans, “Fly, Eagles Fly,” and
midnight-green uniforms, the franchise’s history includes the 1943 “Steagles,” Dick Vermeil’s first Super Bowl
</item 9>

<item 10>
The Philadelphia Eagles’ all-time regular-season record is 568–594–26, with a 22–21 playoff record. They have won four NFL championships, including one Super
Bowl in three appearances; their latest appearance followed a win over New England in Super Bowl LII. Their single-season scoring record is 474 points (2014).
Career leaders: Donovan McNabb in passing yards (32,873) and approximate value (126), LeSean McCoy in rushing (6,792), and
</item 10>

<item 11>
On February 6, 2005, the New England Patriots defeated the Philadelphia Eagles 24–21 at Jacksonville’s Alltel Stadium, earning their third Super Bowl title in
four seasons. After a 14–14 tie entering the fourth quarter, Corey Dillon scored and Adam Vinatieri added a field goal. Donovan McNabb’s late touchdown to Greg
Lewis brought Philadelphia within three, but the Patriots held on. McNabb threw three interceptions; Tom Brady passed for 236 yards and two touchdowns.
</item 11>

<item 12>
The Philadelphia Eagles, nicknamed “The Birds,” have competed since 1933, except as the Phil-Pitt “Steagles” in 1943. They belong to the NFL’s NFC East. Their
championships include NFL titles in 1948, 1949, and 1960, and Super Bowl LII in 2017. They have won four conference titles, 13 division titles, and made 25
playoff appearances. Retired numbers include 5, 15,
</item 12>

<item 13>
Philadelphia Eagles
As of the conclusion of the 2016 season , during the Lurie era , the Eagles are 1 -- 4 in conference championship games and 0 -- 1 in Super Bowls . On August 13
, 2009 , the Eagles signed quarterback Michael Vick . On December 6 , 2009 , Andy Reid became only the 5th coach in NFL history to win 100 or more games with a
single team in a single decade . The other four are Tom Landry , Don Shula , Tony Dungy , and Bill Belichick , all Super Bowl winners . McNabb finally had a
complete receiving corps , between first round draft pick Jeremy Maclin , DeSean Jackson 's 1,000 yard season , and Brent Celek ranking among the top 5 tight
ends in the league . Without Brian Dawkins , defensive end Trent Cole stepped up and became the dominant force on defense with 12 sacks , earning him his second
trip to the Pro Bowl and All - Pro honors .
</item 13>

<item 14>
Doug Pederson
Despite becoming major playoff underdogs due to the loss of Wentz , Foles filled in admirably as the starter , allowing Philadelphia to make it to Super Bowl
LII , their first Super Bowl appearance since the 2004 season . Eventual Super Bowl MVP Foles led the team in a 41 - 33 win over the New England Patriots ,
giving them their first Lombardi Trophy in franchise history and their first league championship since 1960 . Head coaching record ( edit ) Team Year Regular
season Postseason Won Lost Ties Win % Finish Won Lost Win % Result PHI 2016 7 9 0 . 438 4th in NFC East -- -- -- -- PHI 2017 13 0 . 813 1st in NFC East 0 1.000
Won Super Bowl LII Total 20 12 0 .
</item 14>

<item 15>
The Philadelphia Eagles, founded in 1933 and based in Philadelphia, Pennsylvania, have played at several stadiums, including Lincoln Financial Field. They have
won 13 division titles, four conference championships (1960, 1980, 2017 and others listed), and four league championships: 1948, 1949, 1960 and Super Bowl LII
in 2017. Their rivalries include the Cowboys, Giants, Washington and Steelers. The franchise is known for traditions, memorable
</item 15>

<item 16>
Philadelphia Eagles
Championship Super Bowl champions quarterbacks Pro Bowl History League history Executive history Championship history Timeline Defunct franchises Franchise
moves and mergers Los Angeles team history Proposed stadiums 1995 -- 2016 American Football League ( 1960 -- 1969 ) Playoffs Merger NFL Championship ( 1920 --
1969 ) Playoff Bowl Records individual team Super Bowl All time win -- loss Last undefeated Tied games Canceled games Controversies Business Owners Properties
Management Council Competition Committee Collective Bargaining Agreement National Football League Players Association Lockouts Media TV NFL Network NFL RedZone
Radio NFL Films Other Officials Stadiums Chronology Awards All - Pro Hall of Fame Foreign players Player conduct Suspensions Player misconduct Combine Draft
Training camp Rivalries NFL Foundation Culture Cheerleading Color Rush Mascots Lore Nicknames Numbers Retired Sports teams based in Pennsylvania Baseball MLB
Philadelphia Phillies Pittsburgh Pirates IL Lehigh Valley IronPigs Scranton / Wilkes - Barre RailRiders EL Altoona Curve Erie SeaWolves Harrisburg Senators
Reading Fightin Phils NYPL State College Spikes Williamsport Crosscutters ALPB Lancaster Barnstormers York Revolution FL Washington Wild Things Basketball NBA
Philadelphia 76ers G League Erie BayHawks Cricket Lehigh Valley Cricket Club Philadelphia Cricket Club Football NFL Philadelphia Eagles Pittsburgh
</item 16>

<item 17>
Philadelphia Eagles
1944 -- present ) Phil - Pitt `` Steagles '' ( 1943 ) Team nicknames The Birds Championships League championships ( 4 ) NFL championships ( pre-1970 AFL -- NFL
merger ) ( 3 ) 1948 , 1949 , 1960 Super Bowl championships ( 1 ) 2017 ( LII ) Conference championships ( 4 ) NFL Eastern : 1960 NFC : 1980 , 2004 , 2017
Division championships ( 13 ) NFL East : 1947 , 1948 , 1949 NFC East : 1980 , 1988 , 2001 , 2002 , 2003 , 2004 , 2006 , 2010 , 2013 , 2017 Playoff appearances (
25 ) NFL : 1947 , 1948 , 1949 , 1960 , 1978 , 1979 , 1980 , 1981 , 1988 , 1989 , 1990 , 1992 , 1995 , 1996 , 2000 , 2001 , 2002 , 2003 , 2004 , 2006 , 2008 ,
</item 17>

<item 18>
Philadelphia Eagles
This would be Philadelphia 's first Super Bowl win and their fourth league championship ( their first championship since 1960 ) . Foles won Super Bowl MVP going
28 -- 43 with 373 passing yards , 3 touchdowns , and an interception . Nick Foles became the first backup quarterback to start and win a Super Bowl since his
opponent Tom Brady won as the backup for Drew Bledsoe in 2001 .
</item 18>

<item 19>
Founded in 1933 as Philadelphia’s replacement for the bankrupt Frankford Yellow Jackets, the Eagles compete in the NFL’s NFC East. They have four NFL
championships: 1948, 1949, 1960, and Super Bowl LII. Their 1948 and 1949 titles were consecutive shutout victories—the only such back-to-back championships in
NFL history. The 1960 team, led by Norm Van Brocklin, Chuck Bednarik, and coach Buck Shaw, beat
</item 19>

<item 20>
Philadelphia Eagles
2002 , 2003 , 2004 , 2006 , 2008 , 2009 , 2010 , 2013 , 2017 Home fields Baker Bowl ( 1933 -- 1935 ) Philadelphia Municipal Stadium ( 1936 -- 1939 , 1941 )
Connie Mack Stadium ( 1940 , 1942 -- 1957 ) Franklin Field ( 1958 -- 1970 ) Veterans Stadium ( 1971 -- 2002 ) Lincoln Financial Field ( 2003 -- present ) The
Philadelphia Eagles are a professional American football franchise based in Philadelphia , Pennsylvania . The Eagles compete in the National Football League (
NFL ) as a member club of the league 's National Football Conference ( NFC ) East division . They are Super Bowl champions , having won Super Bowl LII , their
fourth NFL title , after winning in 1948 , 1949 , and 1960 . The franchise was established in 1933 as a replacement for the bankrupt Frankford Yellow Jackets ,
when a group led by Bert Bell secured the rights to an NFL franchise in Philadelphia .
</item 20>
=== END ITEM id=d119bf6c9289902f ===

=== ITEM id=de61a14a589deaf6 ===
Gold sentences and facts:
Sentence 0:  She was also a member of a secret society composed exclusively of Cheyenne women.
  Fact 0.0: The woman in question was also a member of a secret society.
  Fact 0.1: The secret society was composed exclusively of Cheyenne women.
Sentence 1: Cheyenne military societies are one of the two central institutions of traditional Cheyenne Indian tribal governance, the other being the Council of Forty-four.
  Fact 1.0: Cheyenne military societies are one of the two central institutions of traditional Cheyenne Indian tribal governance.
  Fact 1.1: The other central institution of traditional Cheyenne Indian tribal governance is the Council of Forty-four.

Retrieved items:
<item 1>
Hanbys Corner, Delaware
The last Hanby to occupy the property, Albert T. Hanby (1881-1947), another son of Samuel, attended West Chester State College before getting his law degree
from Penn Law School.

 Albert became a Philadelphia lawyer and left his farm at Hanby's Corner to be used for the good of "all the children in Delaware".

 He and his wife created a foundation in 1945 to protect the property from further development.

 Today the YMCA operates their Hanby Camp there, and the trust provide scholarships for kids who might not otherwise be able to attend.

 In 2007 that support was over $70,000.
</item 1>

<item 2>
Chief Dull Knife College
Chief Dull Knife College (originally Dull Knife Memorial College) is a small, open-admission, Native American tribal community college and land grant
institution.

 Located on the Northern Cheyenne Indian Reservation, in the city of Lame Deer, it has a current enrollment of about 141 students.

 On average, more than half of its graduates move on to four-year colleges.
</item 2>

<item 3>
Executive Order 13175
Executive Order 13175, "Consultation and Coordination with Indian Tribal Governments," was issued by U.S. President Bill Clinton on November 6, 2000.

 This executive order required federal departments and agencies to consult with Indian tribal governments when considering policies that would impact tribal
communities.

 Executive Order 13175 reiterated the federal government's previously acknowledged commitment to tribal self-government and limited autonomy.
</item 3>

<item 4>
Lucille Watahomigie
Lucille Watahomigie (born 1945 in Valentine, Arizona) is a Hualapai educator and linguist and native speaker of the Hualapai language.

 After receiving her bachelor's degree in elementary education from Northern Arizona University, she returned to the Hualapai community of Peach Springs and
became a teacher at the Peach Springs School.

 She went on to receive her master's degree at the University of Arizona, where she then worked as a professor for three years before returning to the Hualapai
Nation in 1975 to found the Hualapai bilingual and bicultural education program in response to community demand.

 In 1982, she co-authored the first full reference grammar of her language, "Hualapai Reference Grammar", as well as a dictionary, and was instrumental in
developing a practical orthography for Hualapai.

 In 1987, she founded the American Indian Language Development Institute at the University of Arizona, resulting in the linguistic training of many indigenous
language educators and promoting the development and revitalization of native languages in Arizona and throughout the country.
</item 4>

<item 5>
Indian National Council
The Indian National Council was an organisation founded in December 1941 in Bangkok by Indian Nationalists residing in Thailand.

 The organisation was founded from the Thai-Bharat Cultural Lodge on 22 December 1941.

 The founding president of the Council was Swami Satyananda Puri, along with Debnath Das as the founding secretary.

 Along with the Indian Independence League, it came to be one of the two prominent Indian associations that corresponded with I Fujiwara's F Kikan on the scopes
of Japanese assistance to the Indian movement.
</item 5>

<item 6>
Cheyenne military societies
Cheyenne military societies are one of the two central institutions of traditional Cheyenne Indian tribal governance, the other being the Council of Forty-four.

 While council chiefs are responsible for overall governance of individual bands and the tribe as a whole, the headmen of military societies are in charge of
maintaining discipline within the tribe, overseeing tribal hunts and ceremonies, and providing military leadership.

 Historically, council chiefs selected which of the six military societies would assume these duties; after a period of time on-duty, the chiefs would select a
different society to take up the duties.
</item 6>

<item 7>
H-T Ranch
H-T Ranch is a historic ranch complex 10 mi west of Amidon, North Dakota.

 The ranch originally consisted of ten buildings; however, only the ranch house and log barn survive.

 The ranch served as the headquarters of the Little Missouri Cattle Company, which was run by Arthur Clark Hidekoper.

 Hidekober established the ranch in the 1880s, and by the end of the decade, it had become the "most notable" ranch in the area.

 The ranch house, called Shackford, was built in 1896; its uncommon style resembles a bungalow but also borrows from other styles such as the Stick style.

 By 1906, the "Fargo Forum" described the ranch as "the biggest and most important [ranch] in the state" and "one of the largest horse raising outlets in the
world".

 In the same year, Hidekoper sold the 70,000 acre ranch; the sale was the largest land deal in North Dakota history.

 After the sale, a land company reduced the ranch to 5000 acre ; it was later used as a dude ranch in the 1920s.
</item 7>

<item 8>
Northern Cheyenne Indian Reservation
The Northern Cheyenne Indian Reservation (Tsėhéstáno in Cheyenne, formerly named the Tongue River Indian Reservation) is home of the federally recognized
Northern Cheyenne Tribe.

 Located in southeastern Montana, the reservation is approximately 444,000 acres in size and home to approximately 5,000 Cheyenne people.

 The tribal and government headquarters are in Lame Deer, which is also the home of the annual Northern Cheyenne Pow wow.

 The reservation is bounded on the east by the Tongue River and on the west by the Crow Reservation.

 There are small parcels of non-contiguous off-reservation trust lands in Meade County, South Dakota, northeast of the city of Sturgis.

 Its timbered ridges that extend into northwestern South Dakota are part of Custer National Forest and it is approximately 40 mi east of the site of the 1876
Battle of the Greasy Grass (known to most Americans as the Battle of the Little Bighorn).
</item 8>

<item 9>
Eugene Little Coyote
Eugene Little Coyote was the president of the Northern Cheyenne Indian Reservation from 2004 to 2007.

 He was elected in November 2004, defeating the incumbent president, Geri Small.

 However, after a conflict with reservation vice president Rick Wolfname that began in July 2007 escalated, the Northern Cheyenne tribal council declared that
it would oust Little Coyote as the tribe's president.

 Little Coyote was forcibly removed from office and arrested for trespassing in the tribal office building on December 28, 2007.

 It is worth noting that the move by the tribal council to remove Little Coyote from office was deemed unconstitutional and void by the Northern Cheyenne
Constitutional Court.

 The Constitutional Court was however overruled by Bureau of Indian Affairs' regional director Ed Parisian, and later the Assistant Secretary of Indian Affairs
Carl J. Artman.

 Their involvement in this matter set a historical precedence of the BIA directly meddling with tribal governments.
</item 9>

<item 10>
McIntosh County Seat War
The McIntosh County Seat War was a dispute in Oklahoma over the location of the McIntosh County seat that took place between 1907 and 1909.

 Following a pair of elections that resulted in the town of Checotah being designated as the new county seat, the people of Eufaula refused to hand over the
county records.

 As a result, a group of heavily armed men from Chectotah attempted to seize the records, but were forced to surrender during the gunbattle that ensued.

 One year later, after another close election, Eufaula became the permanent county seat.
</item 10>

<item 11>
Council of Forty-four
The Council of Forty-four was one of the two central institutions of traditional Cheyenne Indian tribal governance, the other being the military societies such
as the Dog Soldiers.

 The influence of the Council of Forty-four waned in the face of internal conflict among the Cheyenne about Cheyenne policy toward encroaching white settlers on
the Great Plains, and was dealt a severe blow by the Sand Creek Massacre.
</item 11>

<item 12>
Lean Bear
Lean Bear (Cheyenne name Awoninahku, 1813–1864), alternatively translated as Starving Bear, was a Cheyenne peace chief.

 He was a member of the Council of Forty-four, a tribal governance devoted to maintaining peace with encroaching United States settlers.

 Lean Bear's most notable peace deals include the Treaty of Fort Wise and a meeting with US President Abraham Lincoln.

 His work towards peace between his people and the American settlers in the Southern Plains were cut short when he was murdered by the 1st Colorado Cavalry
Regiment and violent retaliations ensued.
</item 12>

<item 13>
Ehyophsta
Ehyophsta (Cheyenne for "Yellow-Haired Woman") was a Cheyenne woman.

 She was the daughter of Stands-in-the-Timber who died in 1849, and she was the niece of Bad Faced Bull.

 She fought in the Battle of Beecher Island in 1868, and also fought the Shoshone that same year, where she counted coup against one enemy and killed another.

 She fought the Shoshone again in 1869.

 She was also a member of a secret society composed exclusively of Cheyenne women.

 She died in 1915.
</item 13>

<item 14>
Commonwealth System of Higher Education
The Commonwealth System of Higher Education is a statutory designation by the Commonwealth of Pennsylvania that confers "state-related" status on four
universities located within the state.

 The designation establishes the schools as an "instrumentality of the commonwealth" and provides each university with annual, non-preferred financial
appropriations in exchange offering tuition discounts to students that are residents of Pennsylvania and a minority state-representation on each school's board
of trustees.

 Legally, however, the universities remain separate and private entities, operating under their own charters, governed by independent boards of trustees, and
with its assets under their own ownership and control thereby retaining much of the freedom and individuality of private institutions, both administratively and
academically.

 It is the only public-private hybrid system of higher education in the United States that is so construed, although Cornell University, the University of
Delaware, and Rutgers University represent alternative types of public-private university hybrids.
</item 14>

<item 15>
Concho Indian Boarding School
Concho Indian Boarding School (also known as the Cheyenne-Arapaho Boarding School at Concho or Concho Indian School and home to the Concho Demonstration School)
was a boarding school for members of the Cheyenne and Arapaho Tribes and later opened to other Native American students.

 It existed from 1909 to 1983.

 It was located in central Oklahoma, approximately 1 mile south of Concho, Oklahoma and 4 miles north of El Reno, Oklahoma.

 The name of the town and school is the Spanish word for "shell" and was named for the Indian agent, Charles E. Shell.
</item 15>

<item 16>
Lame Deer, Montana
Lame Deer (Meaveʼhoʼeno in Cheyenne) is a census-designated place (CDP) in Rosebud County, Montana.

 The community is named after Miniconjou Lakota chief Lame Deer, who was killed by the U.S. Army in 1877 under a flag of truce south of the town.

 It is the tribal and government agency headquarters of the Northern Cheyenne Indian Reservation.

 This is the location of the Chief Dull Knife College and the annual Northern Cheyenne Powwow.
</item 16>

<item 17>
Cayuga people
The Cayuga people (Cayuga: "Guyohkohnyo" or "Gayogohó:no’", "People of the Great Swamp") was one of the five original constituents of the Haudenosaunee
(Iroquois), a confederacy of Native Americans in New York.

 The Cayuga homeland lay in the Finger Lakes region along Cayuga Lake, between their league neighbors, the Onondaga to the east and the Seneca to the west.

 Today Cayuga people belong to the Six Nations of the Grand River First Nation in Ontario, and the federally recognized Cayuga Nation of New York and the
Seneca-Cayuga Tribe of Oklahoma.
</item 17>

<item 18>
Achomawi
In anthropology, Achomawi (also Achumawi, Ajumawi and Ahjumawi) are the northerly nine (out of eleven) bands of the Pit River tribe of Native Americans who
lived in what is now northeastern California in the United States.

 These nine autonomous bands (also called "tribelets") of the Pit River Indians spoke various dialects of one common language, and the other two bands spoke
dialects of a related language, called Atsugewi.

 The name "Achomawi" means river dwelling (from ajumma, "river") and the band historically inhabited the Fall River Valley and the Pit River from the south end
of Big Valley Mountains, westerly to Pit River Falls.
</item 18>

<item 19>
Cheyenne
The Cheyenne ( ) are one of the Indigenous peoples of the Great Plains and their language is of the Algonquian language family.

 The Cheyenne comprise two Native American tribes, the Só'taeo'o or Só'taétaneo'o (more commonly spelled as Suhtai or Sutaio) and the Tsétsêhéstâhese (also
spelled Tsitsistas).

 These tribes merged in the early 19th century.

 Today, the Cheyenne people are split into two federally recognized Nations: the Southern Cheyenne, who are enrolled in the Cheyenne and Arapaho Tribes in
Oklahoma, and the Northern Cheyenne, who are enrolled in the Northern Cheyenne Tribe of the Northern Cheyenne Indian Reservation in Montana.
</item 19>

<item 20>
Idaho v. Coeur d'Alene Tribe of Idaho
Idaho v. Coeur d'Alene Tribe of Idaho, 521 U.S. 261 (1997), was a United States Supreme Court case in which the Court held that the Coeur d'Alene Tribe could
not maintain an action against the state of Idaho to press its claim to Lake Coeur d'Alene due to the state's Eleventh Amendment immunity from suit,
notwithstanding the exception recognized in "Ex parte Young".

 The case was an important precedent for aboriginal title in the United States and sovereign immunity in the United States.
</item 20>
=== END ITEM id=de61a14a589deaf6 ===
