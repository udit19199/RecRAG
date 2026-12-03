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

=== ITEM id=1dd9a96f40460896 ===
Gold sentences and facts:
Sentence 0: After the 2006 season, Cancela was taken by Toronto FC in the 2006 MLS Expansion Draft, but dealt to the Colorado Rapids in April of the following year in exchange for a Youth International slot to be held by Toronto until 2009. He was waived by the Rapids before the 2008 season.
  Fact 0.0: After the 2006 season, Cancela was taken by Toronto FC in the 2006 MLS Expansion Draft.
  Fact 0.1: Toronto FC dealt Cancela to the Colorado Rapids in April of the following year in exchange for a Youth International slot.
  Fact 0.2: The Youth International slot was to be held by Toronto until 2009.
  Fact 0.3: The Colorado Rapids waived Cancela before the 2008 season.
Sentence 1: The Colorado Rapids are an American professional soccer club based in the Denver suburb of Commerce City, Colorado. The Rapids compete in Major League Soccer (MLS) as a member of the Western Conference. The franchise began play in 1996 as one of the charter clubs in MLS.
  Fact 1.0: The Colorado Rapids are an American professional soccer club.
  Fact 1.1: The Colorado Rapids are based in the Denver suburb of Commerce City, Colorado.
  Fact 1.2: The Colorado Rapids compete in Major League Soccer (MLS).
  Fact 1.3: The Colorado Rapids compete as a member of the Western Conference.
  Fact 1.4: The Colorado Rapids franchise began play in 1996.
  Fact 1.5: The Colorado Rapids were one of the charter clubs in MLS.

Retrieved items:
<item 1>
José Cancela
After the 2006 season, Cancela was taken by Toronto FC in the 2006 MLS Expansion Draft, but dealt to the Colorado Rapids in April of the following year in
exchange for a Youth International slot to be held by Toronto until 2009. He was waived by the Rapids before the 2008 season.
</item 1>

<item 2>
Christian Sánchez (Mexican footballer)
Christian Emmanuel Sánchez Narváez (born April 4, 1989 in Guadalajara, Jalisco) is a Mexican football defender who plays for Alebrijes de Oaxaca in Ascenso MX.
Sánchez was a member of the 2005 FIFA U-17 World Championship squad that won the championship. Sánchez was transferred to Monarcas Morelia on December 14, 2009
but was released after the season.
</item 2>

<item 3>
José Quirante
He played for FC Barcelona and Real Madrid. When playing for Real, he did not give up his attachment to Barcelona. He was the first footballer to play for the
two rivals.
</item 3>

<item 4>
Hugo Casillas
Hugo Casillas (born December 8, 1981 in Guadalajara, Jalisco) is a Mexican soccer player who currently plays defense for Anaheim Bolts of the Professional Arena
Soccer League.
</item 4>

<item 5>
La Liga
The competition format follows the usual double round - robin format. During the course of a season, which lasts from August to May, each club plays every other
club twice, once at home and once away, for 38 matchdays. Teams receive three points for a win, one point for a draw, and no points for a loss. Teams are ranked
by total points, with the highest - ranked club at the end of the season crowned champion.
</item 5>

<item 6>
La Liga
A total of 62 teams have competed in La Liga since its inception. Nine teams have been crowned champions, with Real Madrid winning the title a record 33 times
and Barcelona 24 times. After Athletic Bilbao claimed several titles in the league's early years, Real Madrid dominated the championship from the 1950s through
to the 1980s, when Athletic and neighbours Real Sociedad each won the league twice. From the 1990s onwards, Barcelona (14 titles) and Real Madrid (9 titles)
were both prominent, though La Liga also saw other champions, including Atlético Madrid, Valencia, and Deportivo de La Coruña. In the 2010s, Atlético Madrid
became increasingly strong, forming a trio alongside Real Madrid and Barcelona which occupied the podium places exclusively.
</item 6>

<item 7>
San Jose Earthquakes
The San Jose Earthquakes are an American professional soccer team based in San Jose, California, United States, that competes as a member of the Western
Conference of Major League Soccer (MLS). The franchise began play in 1996 (originally as the San Jose Clash) as one of the charter clubs of the league. The
Earthquakes took part in the first game in MLS history, defeating D.C. United 1–0. The Earthquakes have won two MLS Cup titles, in 2001 and 2003, and two
Supporters' Shields in 2005 and 2012. In 2002, the team played in its first CONCACAF Champions Cup (now called the CONCACAF Champions League), making it to the
quarterfinals.
</item 7>

<item 8>
La Liga
A total of 62 teams have competed in La Liga since its inception. Nine teams have been crowned champions, with Real Madrid winning the title a record 33 times
and Barcelona 25 times. After Athletic Bilbao claimed several titles in the league's early years, Real Madrid dominated the championship from the 1950s through
to the 1980s, when Athletic and neighbours Real Sociedad each won the league twice. From the 1990s onwards, Barcelona (15 titles) and Real Madrid (9 titles)
were both prominent, though La Liga also saw other champions, including Atlético Madrid, Valencia, and Deportivo de La Coruña. In the 2010s, Atlético Madrid
became increasingly strong, forming a trio alongside Real Madrid and Barcelona which occupied the podium places exclusively.
</item 8>

<item 9>
La Liga
The competition format follows the usual double round - robin format. During the course of a season, which lasts from August to May, each club plays every other
club twice, once at home and once away, for a total of 38 matchdays. Teams receive three points for a win, one point for a draw, and no points for a loss. Teams
are ranked by total points, with the highest - ranked club at the end of the season crowned champion.
</item 9>

<item 10>
Jose Miranda (soccer)
In 1989, Miranda joined the Tucson Amigos for the 1989–90 Southwest Independent Soccer League. He earned Rookie of the Year honors with the Amigos. Miranda
graduated from Sunnyside High School. In 1990, Miranda entered Yavapai College where he was a member of the 1990 National Junior College Champions and 1991
National Junior College Runner-Up men’s soccer teams. He then transferred to Sangamon State for the 1992 and 1993 seasons. In 1993, Sangamon State won the NAIA
national men's soccer championship. In 1996, Miranda played for the New Mexico Chiles in the USISL Select League. In 1997, he moved to the Arizona Sahuaros of
the USISL D-3 Pro League. He broke his leg during the season. This led to his taking the boy’s head coaching position at Sunnyside High School. He returned to
playing in 2000 with the Tucson Fireballs. In 2009, Miranda became an assistant coach of the women’s team at Pima Community College.
</item 10>
=== END ITEM id=1dd9a96f40460896 ===

=== ITEM id=515eba24e6a63f4a ===
Gold sentences and facts:
Sentence 0: The Zone 5 Military Museum (Bao Tang Khu 5) is a military museum located at 3 Duy Tân, Da Nang, Vietnam. It covers all Vietnamese resistance to foreign occupation from the Chinese occupation, the First Indochina War with the French, the Vietnam War and the current standoff with China over the Spratly Islands and the Paracel Islands.
  Fact 0.0: The Zone 5 Military Museum (Bao Tang Khu 5) is a military museum located at 3 Duy Tân, Da Nang, Vietnam.
  Fact 0.1: The Zone 5 Military Museum covers all Vietnamese resistance to foreign occupation from the Chinese occupation.
  Fact 0.2: The Zone 5 Military Museum covers the First Indochina War with the French.
  Fact 0.3: The Zone 5 Military Museum covers the Vietnam War.
  Fact 0.4: The Zone 5 Military Museum covers the current standoff with China over the Spratly Islands and the Paracel Islands.
Sentence 1: Phu Luong is a mountain in Vietnam. It has an elevation of above sea level. With a topographic prominence of it is the fourth most prominent peak in Indochina (comprising Vietnam, Laos, and Cambodia). Phu Luong is located within the Sơn La Province of Vietnam.
  Fact 1.0: Phu Luong is a mountain in Vietnam.
  Fact 1.1: Phu Luong has an elevation above sea level (no figure is given in the sentence).
  Fact 1.2: Phu Luong has a topographic prominence (no figure is given in the sentence).
  Fact 1.3: Phu Luong is the fourth most prominent peak in Indochina (comprising Vietnam, Laos, and Cambodia).
  Fact 1.4: Phu Luong is located within the Sơn La Province of Vietnam.
Sentence 2: South Central Coast (Vietnamese: Duyên hải Nam Trung Bộ) is one of the regions of Vietnam. It consists of the independent municipality of Đà Nẵng and seven other provinces. The two southern provinces Ninh Thuận and Bình Thuận are sometimes seen as part of the Southeast region.The Paracel Islands (Hoàng Sa District), and Spratly Islands (Trường Sa District), are also part of this region.
  Fact 2.0: South Central Coast (Vietnamese: Duyên hải Nam Trung Bộ) is one of the regions of Vietnam.
  Fact 2.1: South Central Coast consists of the independent municipality of Đà Nẵng and seven other provinces.
  Fact 2.2: The two southern provinces, Ninh Thuận and Bình Thuận, are sometimes seen as part of the Southeast region.
  Fact 2.3: The Paracel Islands (Hoàng Sa District) are also part of South Central Coast.
  Fact 2.4: The Spratly Islands (Trường Sa District) are also part of South Central Coast.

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
Khong Island
Khong Island or Don Khong is the largest island and the seat of administration in the Si Phan Don riverine archipelago located in the Mekong River, Khong
District, Champasak Province, southern Laos.
</item 2>

<item 3>
Na Khaulom
Na Khaulom or Ban Na Khaulom is a village in Bolikhamsai Province, in western Laos. It lies in Paksan District, to the east by road from Nong Boua and Paksan
near the border with Thailand.Na Khaulom is the eastern point of the road leading out of Paksan. At Na Khaulom the road splits north-south. The small town of
Borikham lies to the north.
</item 3>

<item 4>
Nanjing
Nanjing has some of the oldest and finest museums in China. Nanjing Museum, formerly known as National Central Museum during ROC period, is the first modern
museum and remains as one of the leading museums in China having 400,000 items in its permanent collection,. The museum is notable for enormous collections of
Ming and Qing imperial porcelain, which is among the largest in the world. Other museums include the City Museum of Nanjing in the Chaotian Palace, the Oriental
Metropolitan Museum, the China Modern History Museum in the Presidential Palace, the Nanjing Massacre Memorial Hall, the Taiping Kingdom History Museum,
Jiangning Imperial Silk Manufacturing Museum, Nanjing Yunjin Museum, Nanjing City Wall Cultural Museum, Nanjing Customs Museum in Ganxi House, Nanjing
Astronomical History Museum, Nanjing Paleontological Museum, Nanjing Geological Museum, Nanjing Riverstones Museum, and other museums and memorials such Zheng
He Memorial, Jinling Four Modern Calligraphers Memorial.
</item 4>

<item 5>
Sepon mine
The Sepon mine is one of the largest gold mines in Laos and in the world. The mine is located in the south of the country in Savannakhet Province. The mine has
estimated reserves of 7.65 million oz of gold.
</item 5>

<item 6>
Nong Nam Sai, Sikhio
Nong Nam Sai (หนองน้ำใส) is a sub-district, ("Tambon"), in the Sikhio District of Nakhon Ratchasima Province, Thailand. It was created in 1996, and covers
101 km², 18 villages, and 12,443 citizens.
</item 6>

<item 7>
Pakxan
Paksane, Paksan or Muang Pakxan (Lao ປາກຊັນ) () is a town in Bolikhamsai Province, in western Laos. It is the capital of Paksan District. The Nam Xan River
joins the Mekong River at Paksan on the border with Thailand, opposite Bung Kan. Paksan is well connected to the south of Laos by Route 13.
</item 7>

<item 8>
Nahe mine
The Nahe mine is a large potash mine located in southern Laos in Khammouane Province. Nahe represents one of the largest potash reserves in Laos having
estimated reserves of 226 million tonnes of ore grading 17.5% potassium chloride.
</item 8>

<item 9>
Phú Lương (mountain)
Phu Luong is a mountain in Vietnam. It has an elevation of above sea level. With a topographic prominence of it is the fourth most prominent peak in Indochina
(comprising Vietnam, Laos, and Cambodia). Phu Luong is located within the Sơn La Province of Vietnam.
</item 9>

<item 10>
Nam Nao National Park
Nam Nao National Park is a protected area in Nam Nao District, Phetchabun Province in northern Thailand. It is east of Lom Sak District.
</item 10>

<item 11>
An Phú District
An Phú is a district of An Giang Province in the Mekong Delta region of Vietnam on the border with Cambodia. An Phú juts out at the western edge of Vietnam into
Cambodia. As of 2003 the district had a population of 178,613. The district covers an area of 226 km². The district capital lies at An Phú town.
</item 11>

<item 12>
German military administration in occupied France during World War II
Military Administration in France Militärverwaltung in Frankreich Occupation de la France par l'Allemagne 1940 -- 1944 Flag Emblem German (pink) and Italian
(green) occupation zones of France: the zone occupée, the zone libre, the zone interdite, the Military Administration in Belgium and Northern France, and
annexed Alsace - Lorraine. Status Territory under German military administration Capital Paris Military Commander 1940 -- 1942 Otto von Stülpnagel 1942 -- 1944
Carl - Heinrich von Stülpnagel 1944 Karl Kitzinger Historical era World War II Second Compiègne armistice 22 June 1940 Case Anton 11 November 1942 Liberation of
Paris 25 August 1944 Preceded by Succeeded by French Third Republic Provisional Government of the French Republic
</item 12>

<item 13>
The Code of Conduct and the Vietnam Prisoners of War
The Code of Conduct and the Vietnam War is a report from an individual research project conducted by John McCain, Commander, United States Navy, at the National
War College. It has a 44 pages and was released on April 8, 1974.
</item 13>

<item 14>
Phommathat
Phommathat was the fourth king of Lan Xang (Laos) (ruled 1428–1429). He was Lan Kham Deng's oldest son. He was king for only 10 months. He was assassinated by
Nang Keo Phimpha. He was succeeded by Yukhon.
</item 14>

<item 15>
History of Vietnam
In 207 BC, Qin warlord Triệu Đà (pinyin: Zhao Tuo) established his own independent kingdom in present - day Guangdong / Guangxi area. He proclaimed his new
kingdom as Nam Việt (pinyin: Nanyue), starting the Triệu dynasty. Triệu Đà later appointed himself a commandant of central Guangdong, closing the borders and
conquering neighboring districts and titled himself ``King of Nam Viet ''In 179 BC, he defeated King An Dương Vương and annexed Âu Lạc.
</item 15>

<item 16>
Hubert L. Lee
Hubert Louis Lee (February 2, 1915 – November 5, 1982) was a soldier in the United States Army during the Korean War. He received the Medal of Honor for his
actions on February 1, 1951.
</item 16>

<item 17>
Lâm Đồng Province
Lâm Đồng () is a province located in the Central Highlands () region of Vietnam. Its capital is Da Lat. Lâm Đồng borders Khánh Hòa Province and Ninh Thuận
Province to the east, Đồng Nai Province to the southwest, Bình Thuận Province to the southeast, Đắk Lắk Province to the north, and Đắk Nông Province to the
northwest. It is the only Central Highlands province which does not share its western border with Cambodia.
</item 17>

<item 18>
That Dam
That Dam (Lao ທາດດຳ, meaning Black Stupa) is a large stupa located in Vientiane, Laos. Many Laotians believe it is inhabited by a seven-headed nāga who tried to
protect them from an invasion by the Siamese army in 1827.
</item 18>

<item 19>
Kon Tum Province
Kon Tum Province lies in the Central Highlands region of Vietnam and shares borders with Laos and Cambodia. It has an area of 9,934 square km and a population
of approximately 530,000. The economy is primarily agricultural.
</item 19>

<item 20>
Cái River
The Cái River () is a river of Vietnam. It flows through Khánh Hòa Province and Đắk Lắk Province. The river has a basin area of 1904 km².
</item 20>

<item 21>
Nanjing
A monument to the huge human cost of some of the gigantic construction projects of the early Ming dynasty is the Yangshan Quarry (located some 15–20 km (9–12
mi) east of the walled city and Ming Xiaoling mausoleum), where a gigantic stele, cut on the orders of the Yongle Emperor, lies abandoned, just as it was left
600 years ago when it was understood it was impossible to move or complete it.
</item 21>

<item 22>
Lung Leng
Lung Leng is an archaeological site located in Sa Binh commune, Sa Thầy District, Kon Tum Province of the Central Highlands region of Vietnam.
</item 22>

<item 23>
Minhla, Bago
Minhla is a town and seat of Minhla Township, Tharrawaddy District, in the Bago Region of southern-central Myanmar. It lies approximately 20 kilometres south of
Okpho off National Highway 2. It is located roughly 155 kilometres north of Yangon. Its population in 1908 was 2553. Minhla was occupied during the Third
Anglo-Burmese War.
</item 23>

<item 24>
Khong District, Laos
Khong is a district ("muang") of Champassack Province in southwestern Laos. The district borders Cambodia in the far south and is famous for the Khonephapheng
Waterfalls and the Si Phan Don (4000 Islands) area.
</item 24>

<item 25>
Ban Pae
Ban Pae () is a "tambon" (sub-district) of Chom Thong District, in Chiang Mai Province, Thailand. In 2005 it had a population of 12,050 people. The "tambon"
contains 18 villages.
</item 25>

<item 26>
Thailand
Thailand (/ ˈtaɪlænd / TY - land), officially the Kingdom of Thailand and formerly known as Siam (until 1939 and again from 1946 to 1948), is a country at the
centre of the Indochinese peninsula in Southeast Asia. It is bordered to the north by Myanmar and Laos, to the east by Laos and Cambodia, to the south by the
Gulf of Thailand and Malaysia, and to the west by the Andaman Sea and the southern extremity of Myanmar. Its maritime boundaries include Vietnam in the Gulf of
Thailand to the southeast, and Indonesia and India on the Andaman Sea to the southwest. The capital and largest city is Bangkok. With around 69 million people,
Thailand is the 20th-most - populous country in the world.
</item 26>

<item 27>
Phulrraa
Phulrraa is a village and union council (an administrative subdivision) of Mansehra District in Khyber-Pakhtunkhwa province of Pakistan. It is located in the
south of the district and lies to the west of the district capital Mansehra.
</item 27>

<item 28>
Quán Sứ Temple
Quán Sứ Temple (, is a Buddhist temple located at 73 Quan Su Street, Hanoi, Vietnam. The temple is the headquarters of the Buddhist Sangha of Vietnam.
</item 28>

<item 29>
Xe Kaman River
The Xe Kaman is a river of southeastern Laos. It flows through the Dong Ampham National Biodiversity Conservation Area of Attapeu Province. The river is known
to have populations of dolphins. The area is being destroyed by a dam being built on the river. The village of Ban Hin Dam lies on the river and is where boat
trips are launched.
</item 29>

<item 30>
John Phan
Bon "John" Phan (born October 10, 1974 in Da Nang, Vietnam) is a Vietnamese-American professional poker player based in Stockton, California who is a two time
World Series of Poker bracelet winner and is a winner and four time final tablist of World Poker Tour Championships.
</item 30>

<item 31>
Dwight D. Eisenhower
Eisenhower responded to the French defeat with the formation of the SEATO (Southeast Asia Treaty Organization) Alliance with the U.K., France, New Zealand and
Australia in defense of Vietnam against communism. At that time the French and Chinese reconvened Geneva peace talks; Eisenhower agreed the U.S. would
participate only as an observer. After France and the Communists agreed to a partition of Vietnam, Eisenhower rejected the agreement, offering military and
economic aid to southern Vietnam. Ambrose argues that Eisenhower, by not participating in the Geneva agreement, had kept the U.S out of Vietnam; nevertheless,
with the formation of SEATO, he had in the end put the U.S. back into the conflict.
</item 31>

<item 32>
Battle of Vĩnh Yên
The Battle of Vĩnh Yên (), also called Tran Hung Dao Campaign by Vietminh, which occurred from 13 to 17 January 1951, was a major engagement in the First
Indochina War between the French Union and the Việt Minh. The French Union forces, led by World War II hero Jean de Lattre de Tassigny, inflicted a decisive
defeat on the Việt Minh forces, which were commanded by Võ Nguyên Giáp. The victory marked a turn in the tide of the war, which was previously characterized by
a number of Việt Minh victories.
</item 32>

<item 33>
A Magne
A Magne is a village in south-eastern Laos near the border with Vietnam. It is located in Sa Mouay District in Saravane Province.
</item 33>

<item 34>
Leaders of the Vietnam War
He left his country on a French steamer in 1911 and traveled extensively around the world participating actively in the Communist International before returning
to Vietnam in 1941. He then organized and led the Viet Minh to fight for Vietnamese Independence. He became more popular for his declaration of Vietnam
independence from France, which paraphrased a part of the U.S declaration of independence that says ``All men are created equal... ''Since 1945, he became a
prime minister and president of the Democratic Republic of Vietnam (North Vietnam). In the late 1950s, Ho Chi Minh organized another communist guerrilla
movement widely known as Viet Cong in South Vietnam.
</item 34>

<item 35>
Piang Luang
Piang Luang () is a "tambon" (subdistrict) of Wiang Haeng District, in Chiang Mai Province, Thailand. In 2005 it had a total population of 16,757 people. The
"tambon" contains 9 villages. The town lies near the border with Shan State, Burma.
</item 35>

<item 36>
Ho Chi Minh trail
Hồ Chí Minh Trail Southeastern Laos Ho Chi Minh Trail, 1967 Type Logistical system Site information Controlled by National Liberation Front Site history Built
1959 -- 1975 In use 1959 -- 1975 Battles / wars Operation Barrel Roll Operation Steel Tiger Operation Tiger Hound Operation Commando Hunt Cambodian Incursion
Operation Lam Son 719 Ho Chi Minh Campaign Operation Left Jab Operation Honorable Dragon Operation Diamond Arrow Project Copper Operation Phiboonpol Operation
Sayasila Operation Bedrock Operation Thao La Operation Black Lion Garrison information Past commanders Võ Bẩm Phan Trọng Tuệ Đồng Sỹ Nguyên Hoàng Thế Thiện
Garrison 5,000 -- 60,000
</item 36>

<item 37>
Lâm Thao District
Lâm Thao is a rural district of Phú Thọ Province in the Northeast region of Vietnam. As of 2003 the district had a population of 106,610. The district covers an
area of 115 km². The district capital lies at Lâm Thao.
</item 37>

<item 38>
VTV2
Launched on 1 January 1990, VTV2 is dedicated to the broadcast of education and cultural programs. Since 1 January 2012, the channel has broadcast for 24 hours
a day. In 1993, Vietnam Television signed an accord with Canal France Television of France Télévisions to broadcast selected programs of the latter channel.
This channel has broadcasting HDTV version from 19 May 2015.
</item 38>

<item 39>
Thới Bình District
Thới Bình is a rural district of Cà Mau Province in the Mekong Delta region of Vietnam. As of 2003 the district had a population of 138,763. The district covers
an area of 631 km². The district capital lies at Thới Bình. Thới Bình borders U Minh District to the west, Kiên Giang Province to the north, Bạc Liêu Province
to the east and northeast, and Cà Mau to the south.
</item 39>

<item 40>
Qing dynasty
Early during the Taiping Rebellion, Qing forces suffered a series of disastrous defeats culminating in the loss of the regional capital city of Nanjing in 1853.
Shortly thereafter, a Taiping expeditionary force penetrated as far north as the suburbs of Tianjin, the imperial heartlands. In desperation the Qing court
ordered a Chinese official, Zeng Guofan, to organize regional and village militias into an emergency army called tuanlian. Zeng Guofan's strategy was to rely on
local gentry to raise a new type of military organization from those provinces that the Taiping rebels directly threatened. This new force became known as the
Xiang Army, named after the Hunan region where it was raised. The Xiang Army was a hybrid of local militia and a standing army. It was given professional
training, but was paid for out of regional coffers and funds its commanders — mostly members of the Chinese gentry — could muster. The Xiang Army and its
successor, the Huai Army, created by Zeng Guofan's colleague and mentee Li Hongzhang, were collectively called the "Yong Ying" (Brave Camp).
</item 40>

<item 41>
Sa Thầy District
Sa Thầy is a rural district of Kon Tum Province in the Central Highlands region of Vietnam. This is a very mountainous district, with many hydro electric dam
projects located along the major rivers. The district has one of the lowest population densities in Vietnam. As of 2003 the district had a population of 29,605.
The district covers an area of 2,412 km². The district capital lies at Sa Thầy.
</item 41>

<item 42>
Museum of Trade Ceramics
The Museum of Trade Ceramics is located in Hoi An, central Vietnam. It is a museum showcasing the origins and history of the town and the region in the context
of historic trade and relationships with foreign nations such as China, India, Japan, the Philippines and Thailand. The building housing the museum is itself an
attractively restored traditional wooden house of Hoi An's old quarter, which, on account of design similarity and a historically significant local Japanese
trading community, is likened to those of Kyoto.
</item 42>

<item 43>
A Doi
A Doi is a village in south-eastern Laos near the border with Vietnam. It is located in Kaleum District in Sekong Province.
</item 43>

<item 44>
South Central Coast
South Central Coast (Vietnamese: Duyên hải Nam Trung Bộ) is one of the regions of Vietnam. It consists of the independent municipality of Đà Nẵng and seven
other provinces. The two southern provinces Ninh Thuận and Bình Thuận are sometimes seen as part of the Southeast region.The Paracel Islands (Hoàng Sa
District), and Spratly Islands (Trường Sa District), are also part of this region.
</item 44>

<item 45>
Clayton Lake State Park
Visitor activities include picnicking, camping, and fishing at the lake, as well as viewing one of the most extensive dinosaur trackways in North America.
Clayton Lake was created by the New Mexico Department of Game and Fish in 1955 as a fishing lake and winter waterfowl resting area.
</item 45>

<item 46>
Muang Kham, Chiang Rai
Muang Kham () is a village and "tambon" (subdistrict) of Phan District, in Chiang Rai Province, Thailand. In 2005 it had a total population of 8837 people. The
"tambon" contains 17 villages.
</item 46>

<item 47>
Ban Kenpha
Ban Kenpha is a village in Houaphanh Province, northeastern Laos. It is to the northeast of Vieng Kham, not far from Muang Xon.
</item 47>

<item 48>
Pak Tam Chung
Pak Tam Chung () is an area in the southern part of the Sai Kung Peninsula in the New Territories of Hong Kong. It is administratively under the Sai Kung
District.
</item 48>

<item 49>
Vietnamese đồng
In 1985, notes were introduced in denominations of 5 hào, 1, 2, 5, 10, 20, 30, 50, 100, and 500 đồng. As inflation became endemic, these first banknotes were
followed by 200, 1,000, 2,000, and 5,000 đồng notes in 1987, by 10,000 and 50,000 đồng notes in 1990, by a 20,000 đồng note in 1991, a 100,000 đồng note in
1994, a 500,000 đồng note in 2003, and a 200,000 đồng note in 2006. Banknotes with denominations of 5,000 đồng and under have been discontinued from production,
but as of 2015 are still in wide circulation.Five banknote series have appeared. Except for the current series, dated 2003, all were confusing to the user,
lacking unified themes and coordination in their designs.
</item 49>

<item 50>
Pong Noi
Pong Noi () is a village and "tambon" (sub-district) of Doi Luang District, in Chiang Rai Province, Thailand. In 2005 it had a population of 4,928 people. The
"tambon" contains 10 villages.
</item 50>

<item 51>
Southeast Asia
The climate in Southeast Asia is mainly tropical–hot and humid all year round with plentiful rainfall. Northern Vietnam and the Myanmar Himalayas are the only
regions in Southeast Asia that feature a subtropical climate, which has a cold winter with snow. The majority of Southeast Asia has a wet and dry season caused
by seasonal shift in winds or monsoon. The tropical rain belt causes additional rainfall during the monsoon season. The rain forest is the second largest on
earth (with the Amazon being the largest). An exception to this type of climate and vegetation is the mountain areas in the northern region, where high
altitudes lead to milder temperatures and drier landscape. Other parts fall out of this climate because they are desert like.
</item 51>

<item 52>
Nam Theun
Nam Theun, also known as Khading, is a river in Laos, in Khammouane and Bolikhamsai Provinces. Together with its tributaries Nam One, Nam Noy, and Nam Theun it
has total length of and drains an area of . "Nam Theun" is also three options for large dams on the same river, called Nam Theun 1, Nam Theun 1-2 and Nam Theun
2. Nam Theun 2, which was considered the most economic of the three options, is in operation.
</item 52>

<item 53>
Fort Vredeburg Museum
Fort Vredeburg Museum (Official Indonesian name, Museum Benteng Vredeburg Yogyakarta), was a former colonial fortress located in the city of Yogyakarta. The
military complex has been converted into an Independence Struggle Museum which was opened in 1992. It is located in front of Gedung Agung and Kraton Yogyakarta
(Sultan's Palace).
</item 53>

<item 54>
Route 3 (Laos)
Route 3 is an important link in the north of Laos between China and Thailand. The 197 km route begins in the provincial capital Luang Namtha, Louang Namtha
Province, Laos. It runs southwestwards reaching the provincial capital of Ban Houayxay, Bokeo Province, on river Mekong. On completion of the Fourth Thai-Lao
Friendship Bridge it will end there. China is interested in improving traffic routes to Southeast Asia, to be financed with together with Thailand. China has
the main share in the expansion of highways in Laos. The Laotian section is part of the Kunming–Bangkok Expressway, which is part of the Asian Highway AH3.
</item 54>

<item 55>
Vietnamese đồng
In 1978, the State Bank of Vietnam (Ngân hàng Nhà nước Việt Nam) introduced notes in denominations of 5 hào, 1, 5, 10, 20, and 50 đồng dated 1976. In 1980, 2
and 10 đồng notes were added, followed by 30 and 100 đồng notes in 1981. These notes were discontinued in 1985 as they gradually lost value due to inflation and
economic instability.
</item 55>

<item 56>
Ban Nampo
Ban Nampo is a village in Vientiane Province, Laos. It is located north along Route 13 from Vang Vieng, not far from the eastern bank of the Nam Song River. The
Nam Po River flows into the Nam Song to the south. To the north is the village of Pak Pok.
</item 56>

<item 57>
Kon Ka Kinh National Park
Kon Ka Kinh National Park () is a national park of Vietnam, established by the decision (167/2002/QĐ-TTg) on November 25, 2002 of the then Prime Minister, Phan
Văn Khải.
</item 57>

<item 58>
Tham Non
Tham Non is a cave to the north of Vang Vieng, Laos. It is located in close proximity to the Nam Song River.
</item 58>

<item 59>
Five Fingers Group
The Five Fingers Group (also known as "The Five Fingers") is a group of summits on the divide between Pitt Lake and Coquitlam Lake and north of Widgeon Lake, in
British Columbia, Canada. The nearest populated areas are Anmore and Coquitlam. The peaks, all part of the same massif, are named for the fingers of a hand, but
none of the names are official
</item 59>

<item 60>
Freeflight International Airport
Freeflight International Airport, also known as Dyess Army Airfield, is a military airbase at Roi-Namur on Kwajalein Atoll, Marshall Islands. It is owned by the
United States Army. This airport is assigned the location identifier ROI by the FAA, but has received no designation by the IATA.
</item 60>

<item 61>
APEC Vietnam 2006
APEC Vietnam 2006 was a series of political meetings held around Vietnam between the 21 member economies of the Asia-Pacific Economic Cooperation during 2006.
Various meetings were held across Vietnam in 2006. Leaders from all the member countries met from 18 to 19 November 2006 in Hanoi. Notable objectives that APEC
Vietnam 2006 aimed to achieve included advancing free trade and investments, enhancing human security and building stronger societies and a more dynamic and
harmonious community. The theme surrounding this APEC meeting was towards a dynamic community for sustainable development and prosperity.
</item 61>

<item 62>
Majura Training Area
The Majura Training Area (MTA) is a facility belonging to the Australian Department of Defence located to the east of Mount Majura in the Majura district in the
Australian Capital Territory, Australia. The MTA is used primarily by the Australian Army for the conduct of field exercises and weapon qualification shoots.
The MTA is located near to the Royal Military College, Duntroon and the Australian Defence Force Academy and is frequently used by these training
establishments. Accommodation and support on the range is through 'Camp Blake', which consists of headquarters buildings, Q-Store, Mess, Staff accommodation and
amenities and trainee accommodation and amenities.
</item 62>

<item 63>
Nam Khan
Nam Khan is a river in Laos. It flows through Luang Prabang. It is a major tributary of the river Mekong, with which it joins at Luang Prabang.
</item 63>

<item 64>
Ban Pha Tang
Ban Pha Tang or Ban Phatang is a small town in Vientiane Province, Laos. It is located north along Route 13 from Vang Vieng, north of Ban Pakpo, on the bank of
the Nam Song River. From Ban Pha Tang, the road climbs steeply to Ban Phahom, Ban Thieng and Muang Kasi. Lonely Planet describes it as a "pretty riverside
village named after Pha Tang, a towering limestone cliff. The town's bridge offers a very photogenic view of its namesake." Phatang Resort lies to the south of
the settlement.
</item 64>

<item 65>
Sam Houston National Forest
The Sam Houston National Forest, one of four National Forests in Texas, is located 50 miles north of Houston. The forest is administered together with the other
three United States National Forests and two National Grasslands located entirely in Texas, from common offices in Lufkin, Texas. The units include Angelina,
Davy Crockett, Sabine, and Sam Houston National Forests, plus Caddo National Grassland and Lyndon B. Johnson National Grassland. There are local ranger district
offices located in New Waverly.
</item 65>

<item 66>
Phù Yên District
Phú Yên is a rural district of Sơn La Province in the Northwest region of Vietnam. As of 2003, the district had a population of 103,459. The district covers an
area of 1,227 km². The district capital lies at Phú Yên.
</item 66>

<item 67>
Phan Huy Quát
Phan Huy Quát (Hà Tĩnh Province, 12 June 1908 – 27 April 1979) served as acting Prime Minister of the State of Vietnam and also as Prime Minister of the
Republic of Vietnam.
</item 67>

<item 68>
Mueang Phan
Mueang Phan () is a village and "tambon" (subdistrict) of Phan District, in Chiang Rai Province, Thailand. In 2005 it had a total population of 19,326 people.
The "tambon" contains 25 villages.
</item 68>

<item 69>
Ban Hinlat
Ban Hinlat is a fishing village in Mounlapamok District, Champasak Province, in southern Laos. It is located near the border with Cambodia.
</item 69>

<item 70>
Bang Bon District
Bang Bon (Thai: บางบอน, pronounced [bāːŋ bɔ̄ːn]) is one of the 50 districts (khet) of Bangkok, Thailand. Its neighbours, clockwise from north, are Bang Khae,
Phasi Charoen, Chom Thong, and Bang Khun Thian districts of Bangkok, Mueang Samut Sakhon District and Krathum Baen District of Samut Sakhon Province, and Nong
Khaem District of Bangkok.
</item 70>

<item 71>
Lâm Quang Thi
Lieutenant General Lâm Quang Thi (born 1932) was a senior military officer in the Army of the Republic of Vietnam during the Vietnam War.
</item 71>

<item 72>
Thailand
Thailand (/ ˈtaɪlænd / TY - land), officially the Kingdom of Thailand and formerly known as Siam, is a country at the center of the Southeast Asian Indochinese
peninsula composed of 76 provinces. At 513,120 km (198,120 sq mi) and over 68 million people, Thailand is the world's 50th largest country by total area and the
21st-most - populous country. The capital and largest city is Bangkok, a special administrative area. Thailand is bordered to the north by Myanmar and Laos, to
the east by Laos and Cambodia, to the south by the Gulf of Thailand and Malaysia, and to the west by the Andaman Sea and the southern extremity of Myanmar. Its
maritime boundaries include Vietnam in the Gulf of Thailand to the southeast, and Indonesia and India on the Andaman Sea to the southwest. Although nominally a
constitutional monarchy and parliamentary democracy, the most recent coup in 2014 established a de facto military dictatorship.
</item 72>

<item 73>
Zhejiang
Zhejiang is mountainous and has therefore fostered the development of many distinct local cultures. Linguistically speaking, Zhejiang is extremely diverse. Most
inhabitants of Zhejiang speak Wu, but the Wu dialects are very diverse, especially in the south, where one valley may speak a dialect completely unintelligible
to the next valley a few kilometers away. Other varieties of Chinese are spoken as well, mostly along the borders; Mandarin and Huizhou dialects are spoken on
the border with Anhui, while Min dialects are spoken on the border with Fujian. (See Hangzhou dialect, Shaoxing dialect, Ningbo dialect, Wenzhou dialect,
Taizhou dialect, Jinhua dialect, and Quzhou dialect for more information).
</item 73>

<item 74>
Vat Yotkeo
Vat Yotkeo was a temple in Laos which was built between during the rule of King Sai Setthathirat. It was destroyed in 1828 by the Thais, who burned and pillaged
Vientiane following the defeat of the last king of the Vientiane dynasty of Lan Xang, Chao Anouvong.
</item 74>

<item 75>
Storck Barracks
Storck Barracks/Illesheim Kaserne is a United States Army facility adjacent to Illesheim, Germany, located about 15 miles northwest of Ansbach (Bavaria), about
240 miles south-southwest of Berlin.
</item 75>

<item 76>
Doi Chiang Dao
Doi Chiang Dao (, ), also known as Doi Luang Chiang Dao (, ), is a 2,175 m high mountain in Chiang Dao District of Chiang Mai Province, Thailand. It is one of
the highest peaks of the Daen Lao Range on the Thai side of the border.
</item 76>

<item 77>
Đồng Sĩ Nguyên
Đồng Sĩ Nguyên, also spelled Đồng Sỹ Nguyên, other name Nguyễn Hữu Vũ (1 March 1923 – 4 April 2019), was a Vietnamese soldier and politician. He was Deputy
Prime Minister of Vietnam, a member of the Politburo of the Communist Party of Vietnam, lieutenant-general of the North Vietnamese Army, and minister of
transport of Vietnam. He was born in Quảng Bình Province, home to general Võ Nguyên Giáp and Ngô Đình Diệm, president of the Republic of Vietnam.
</item 77>

<item 78>
Ban Sam Ruen
Ban Sam Ruen (Thai: บ้านสามเรือน) is a village in the Nakhon Pa Mak subdistrict of Amphoe Bang Krathum District of Phitsanulok Province, Thailand.
</item 78>

<item 79>
Zone 5 Military Museum, Danang
The Zone 5 Military Museum (Bao Tang Khu 5) is a military museum located at 3 Duy Tân, Da Nang, Vietnam. It covers all Vietnamese resistance to foreign
occupation from the Chinese occupation, the First Indochina War with the French, the Vietnam War and the current standoff with China over the Spratly Islands
and the Paracel Islands.
</item 79>

<item 80>
Air Force Armament Museum
The Air Force Armament Museum, adjacent to Eglin Air Force Base, Florida, is the only facility in the U.S. dedicated to the display of Air Force armament.
Founded in 1975, it was originally located in a converted gymnasium on the northeastern edge of the Eglin main base, adjacent to Valparaiso, Florida.
</item 80>

<item 81>
Mount Cẩn
núi Cẩn is a mountain of the Xuân Sơn National Park in Phú Thọ Province in northern Vietnam. It is the third highest point in the park at 1144 metres. The Park
also contains núi Voi and núi Ten.
</item 81>

<item 82>
Nông Văn Vân
Nông Văn Vân (農文雲, ?–1835) was the leader of a peasant revolt in Vietnam from 1833-1835. Although the revolt is often seen as Nùng tribal separatism, historian
Nguyễn Phan Quang argues that the revolt had national aspirations.
</item 82>

<item 83>
Dwight D. Eisenhower
In late 1954, Gen. J. Lawton Collins was made ambassador to "Free Vietnam" (the term South Vietnam came into use in 1955), effectively elevating the country to
sovereign status. Collins' instructions were to support the leader Ngo Dinh Diem in subverting communism, by helping him to build an army and wage a military
campaign. In February 1955, Eisenhower dispatched the first American soldiers to Vietnam as military advisors to Diem's army. After Diem announced the formation
of the Republic of Vietnam (RVN, commonly known as South Vietnam) in October, Eisenhower immediately recognized the new state and offered military, economic,
and technical assistance.
</item 83>

<item 84>
A Lưới District
A Lưới is a rural district of Thừa Thiên-Huế Province in the North Central Coast region of Vietnam. It is located west in the highly mountainous area of A Shau
Valley bordering Laos. The population includes many Bru, Hoa and Tà Ôi people. As of 2003 the district had a population of 38,616. The district covers an area
of 1,229 km² and its capital lies at A Lưới, a former French airfield, later used by the Americans in Operation Delaware and then by the North Vietnamese for
courier flights.
</item 84>

<item 85>
Vajiralongkorn Dam
Vajiralongkorn Dam (; ), also called the Khao Laem Dam (), is a concrete-faced rock-fill dam (CFRD) in Thong Pha Phum District in Kanchanaburi, Thailand. The
dam lies across the Khwae Noi River (River Kwai) and was renamed Vajiralongkorn Dam after King Vajiralongkorn on 13 July 2001 when he was crown prince.
Vajiralongkorn Dam is Thailand's first CFRD and supplies a 300 MW hydroelectric power station with water. The dam was built and is managed by the Electricity
Generating Authority of Thailand (EGAT).
</item 85>

<item 86>
Northeast (Vietnam)
The northern part junction with Vietnam-China border are the plateau (highland) turns from west to east are: Bắc Hà, Quản Bạ, Đồng Văn. Two first plateau has an
average elevation of 1000-1200m. Đồng Văn Plateau is 1600m. River and stream flowing through the plateau created a long and deep canyons. There are also some
small plain, which is Thất Khê, Lạng Sơn, Lộc Bình, Cao Bằng.
</item 86>

<item 87>
A Don
A Don is a village in south-eastern Laos near the border with Vietnam. It is located in Kaleum District in Sekong Province.
</item 87>

<item 88>
Lumapas, Brunei-Muara
Lumapas is a mukim in the Brunei-Muara district of Brunei. It is located in the south of the Brunei-Muara district, bordering the water village mukims and Mukim
Kianggeh to the north, Mukim Kota Batu and Pulau Berambang (Kota Batu) to the north and east, Limbang, Sarawak (Malaysia) to the east and south, Mukim Pengkalan
Batu to the west and Mukim Kilanas to the west and north.
</item 88>

<item 89>
Laotian diaspora
The Laotian diaspora consists of roughly 800,000 (2.5 million estimated 2018 by Seangdao Somsy LHK LLX) people, both descendants of early emigrants from Laos,
as well as more recent refugees who escaped the country following its communist takeover as a result of the Laotian Civil War. The overwhelming majority of
overseas Laotians live in just three countries: Thailand, the United States, and France.
</item 89>

<item 90>
Ou Reang Ov District
Ou Reang Ov District () is a district ("srok") located in Tboung Khmum Province, Cambodia. The district capital is Ou Reang Ov town located around 30 kilometres
south of the provincial capital of Kampong Cham by road. Ou Reang Ov lies on the border where Tboung Khmum, Kampong Cham and Prey Veng provinces meet; the town
of Prey Veng is only 42 kilometres away by road.
</item 90>

<item 91>
Cả River
The Cả River (Laotian: Nam Khan, Vietnamese: Sông Cả or better known as sông Lam or Lam River wikt:蓝) is a river in mainland Southeast Asia. It originates in
the Loi Mountains of Laos, crossing Laos's Xiangkhouang Province, Vietnam's Nghệ An and Hà Tĩnh provinces and empties into the Gulf of Tonkin, on the North
Central Coast of Vietnam, after a 512 km journey. The Cả River zone is classified as 300 km by the Vietnam Geographical Survey. The Bến Thủy bridge, crossing
into Bến Thủy, Vinh, crosses the Cả River on its Cửa Hội estuary.
</item 91>

<item 92>
The Pentagon
The Pentagon is the headquarters of the United States Department of Defense, located in Arlington County, Virginia, across the Potomac River from Washington,
D.C. As a symbol of the U.S. military, The Pentagon is often used metonymically to refer to the U.S. Department of Defense.
</item 92>

<item 93>
Viengthong District, Houaphanh
Viengthong is a district ("muang") of Houaphanh Province in northeastern Laos. It is the gateway to the Nam Et-Phou Louey National Protected Area (NPA), which
is home to a number of endangered species including tigers. The park headquarters are in the town.
</item 93>

<item 94>
Chongzuo
Chóngzuǒ (; ) is a prefecture-level city in the south of Guangxi Zhuang Autonomous Region along the Sino-Vietnamese border. It is home to one of China's largest
Zhuang populations.
</item 94>

<item 95>
Trammels, Missouri City, Texas
Trammels was an unincorporated area near State Highway 6 in eastern Fort Bend County. The one-time community was annexed by the municipality of Missouri City, a
Houston suburb. Trammels was located fourteen miles northeast of Richmond at the junction of a graded and drained road and Texas State Highway 6.
</item 95>

<item 96>
Lam Takhong Dam
The Lam Takhong Dam (; ) is an embankment dam on the Lam Takhong River between Pak Chong District and Sikhio District in Nakhon Ratchasima Province, Thailand.
The dam was originally constructed in 1974 for the purposes of irrigation and water supply but after 2002, its water storage also serves as the lower reservoir
for the Lam Takhong pumped storage power plant, Thailand's first power plant of that type.
</item 96>

<item 97>
A Lim
A Lim is a village in south-eastern Laos near the border with Vietnam. It is located in Kaleum District in Sekong Province.
</item 97>

<item 98>
Petrie Airfield
Petrie Airfield was a World War II military airfield located just to the south of the North Pine River in Petrie, Queensland, Australia. After the war, the
airfield was dismantled and the area is now part of the urban area of Petrie-Strathpine.
</item 98>

<item 99>
Ban Pakpo
Ban Pakpo, also Pak Pok or Pakpo, is a village in Vientiane Province, Laos. It is located north along Route 13 from Vang Vieng, not far from the eastern bank of
the Nam Song River. To the northwest of the village is the Tham Pha Thao cave and the Tham Sang Triangle of four caves.
</item 99>

<item 100>
Robert R. Garwood
Often cited as the last verified American POW from the Vietnam War, Garwood was taken to North Vietnam in 1969, and reportedly was released in 1973 along with
the other American POWs. However, he did not return to the United States until March 22, 1979.
</item 100>
=== END ITEM id=515eba24e6a63f4a ===

=== ITEM id=e4a2fe861c58d3ff ===
Gold sentences and facts:
Sentence 0: Business @ the Speed of Thought is a book written by Bill Gates and Collins Hemingway in 1999. It discusses how business and technology are integrated, and explains how digital infrastructures and information networks can help someone get an edge on the competition.
  Fact 0.0: Business @ the Speed of Thought is a book written by Bill Gates and Collins Hemingway in 1999.
  Fact 0.1: Business @ the Speed of Thought discusses how business and technology are integrated.
  Fact 0.2: Business @ the Speed of Thought explains how digital infrastructures and information networks can help someone get an edge on the competition.
Sentence 1: The release of Windows 98 was preceded by a notable press demonstration at COMDEX in April 1998. Microsoft CEO Bill Gates was highlighting the operating system's ease of use and enhanced support for Plug and Play (PnP). However, when presentation assistant Chris Capossela hot plugged a USB scanner in, the operating system crashed, displaying a Blue Screen of Death. Bill Gates remarked after derisive applause and cheering from the audience, "That must be why we're not shipping Windows 98 yet." Video footage of this event became a popular Internet phenomenon.
  Fact 1.0: The release of Windows 98 was preceded by a notable press demonstration at COMDEX in April 1998.
  Fact 1.1: Microsoft CEO Bill Gates was highlighting the operating system's ease of use at the Windows 98 demonstration.
  Fact 1.2: Bill Gates was highlighting the enhanced support for Plug and Play (PnP) at the Windows 98 demonstration.
  Fact 1.3: When presentation assistant Chris Capossela hot plugged a USB scanner in, the operating system crashed.
  Fact 1.4: The crash displayed a Blue Screen of Death.
  Fact 1.5: Bill Gates remarked after derisive applause and cheering from the audience, "That must be why we're not shipping Windows 98 yet."
  Fact 1.6: Video footage of this event became a popular Internet phenomenon.

Retrieved items:
<item 1>
Friedrich Hayek
Hayek's work on the microeconomics of the choice theoretics of investment, non-permanent goods, potential permanent resources, and economically-adapted
permanent resources mark a central dividing point between his work in areas of macroeconomics and that of almost all other economists. Hayek's work on the
macroeconomic subjects of central planning, trade cycle theory, the division of knowledge, and entrepreneurial adaptation especially, differ greatly from the
opinions of macroeconomic "Marshallian" economists in the tradition of John Maynard Keynes and the microeconomic "Walrasian" economists in the tradition of Abba
Lerner.
</item 1>

<item 2>
Alfred North Whitehead
Whitehead has had some influence on philosophy of business administration and organizational theory. This has led in part to a focus on identifying and
investigating the effect of temporal events (as opposed to static things) within organizations through an “organization studies” discourse that accommodates a
variety of 'weak' and 'strong' process perspectives from a number of philosophers. One of the leading figures having an explicitly Whiteheadian and
panexperientialist stance towards management is Mark Dibben, who works in what he calls "applied process thought" to articulate a philosophy of management and
business administration as part of a wider examination of the social sciences through the lens of process metaphysics. For Dibben, this allows "a comprehensive
exploration of life as perpetually active experiencing, as opposed to occasional – and thoroughly passive – happening." Dibben has published two books on
applied process thought, Applied Process Thought I: Initial Explorations in Theory and Research (2008), and Applied Process Thought II: Following a Trail Ablaze
(2009), as well as other papers in this vein in the fields of philosophy of management and business ethics.
</item 2>

<item 3>
Great man theory
The great man theory is a 19th - century idea according to which history can be largely explained by the impact of great men, or heroes; highly influential
individuals who, due to either their personal charisma, intelligence, wisdom, or political skill used their power in a way that had a decisive historical
impact. The theory was popularized in the 1840s by Scottish writer Thomas Carlyle, but in 1860 Herbert Spencer formulated a counter-argument that has remained
influential throughout the 20th century to the present: Spencer said that such great men are the products of their societies, and that their actions would be
impossible without the social conditions built before their lifetimes.
</item 3>

<item 4>
Timothy Gallwey
W. Timothy Gallwey (born 1938 in San Francisco) is an author who has written a series of books in which he has set forth a new methodology for coaching and for
the development of personal and professional excellence in a variety of fields that he calls "the Inner Game". Since he began writing in the 1970s, his books
include "The Inner Game of Tennis", "The Inner Game of Golf", "The Inner Game of Music" (with Barry Green), "Inner Skiing" and "The Inner Game of Work".
Gallwey's seminal work is "The Inner Game of Tennis", with more than one million copies in print. Besides sports, his training methods have been applied to the
fields of business, health, and education.
</item 4>

<item 5>
Business @ the Speed of Thought
Business @ the Speed of Thought is a book written by Bill Gates and Collins Hemingway in 1999. It discusses how business and technology are integrated, and
explains how digital infrastructures and information networks can help someone get an edge on the competition.
</item 5>

<item 6>
Physics of the Future
Physics of the Future: How Science Will Shape Human Destiny and Our Daily Lives by the Year 2100 is a 2011 book by theoretical physicist Michio Kaku, author of
"Hyperspace" and "Physics of the Impossible". In it Kaku speculates about possible future technological development over the next 100 years. He interviews
notable scientists about their fields of research and lays out his vision of coming developments in medicine, computing, artificial intelligence,
nanotechnology, and energy production. The book was on the New York Times Bestseller List for five weeks.
</item 6>

<item 7>
History of economic thought
Milton Friedman (1912 -- 2006) of the Chicago School of Economics is one of the most influential economists of the late 20th, century, receiving the Nobel Prize
in Economics in 1976. He is known for A Monetary History of the United States (1963), in which he argued that the Great Depression was caused by the policies of
the Federal Reserve. Friedman argues that laissez - faire government policy is more desirable than government intervention in the economy. Governments should
aim for a neutral monetary policy oriented toward long - run economic growth, by gradual expansion of the money supply. He advocates the quantity theory of
money, that general prices are determined by money. Therefore, active monetary (e.g. easy credit) or fiscal (e.g. tax and spend) policy can have unintended
negative effects. In Capitalism and Freedom (1962), Friedman wrote:
</item 7>

<item 8>
Alfred North Whitehead
To put it another way, a thing or person is often seen as having a "defining essence" or a "core identity" that is unchanging, and describes what the thing or
person really is. In this way of thinking, things and people are seen as fundamentally the same through time, with any changes being qualitative and secondary
to their core identity (e.g. "Mark's hair has turned gray as he has gotten older, but he is still the same person"). But in Whitehead's cosmology, the only
fundamentally existent things are discrete "occasions of experience" that overlap one another in time and space, and jointly make up the enduring person or
thing. On the other hand, what ordinary thinking often regards as "the essence of a thing" or "the identity/core of a person" is an abstract generalization of
what is regarded as that person or thing's most important or salient features across time. Identities do not define people, people define identities. Everything
changes from moment to moment, and to think of anything as having an "enduring essence" misses the fact that "all things flow", though it is often a useful way
of speaking.
</item 8>

<item 9>
Friedrich Hayek
With the help of Mises, in the late 1920s Hayek founded and served as director of the Austrian Institute for Business Cycle Research, before joining the faculty
of the London School of Economics (LSE) in 1931 at the behest of Lionel Robbins. Upon his arrival in London, Hayek was quickly recognised as one of the leading
economic theorists in the world, and his development of the economics of processes in time and the co-ordination function of prices inspired the ground-breaking
work of John Hicks, Abba Lerner, and many others in the development of modern microeconomics.
</item 9>

<item 10>
Friedrich Hayek
Hayek's principal investigations in economics concerned capital, money, and the business cycle. Mises had earlier applied the concept of marginal utility to the
value of money in his Theory of Money and Credit (1912), in which he also proposed an explanation for "industrial fluctuations" based on the ideas of the old
British Currency School and of Swedish economist Knut Wicksell. Hayek used this body of work as a starting point for his own interpretation of the business
cycle, elaborating what later became known as the "Austrian Theory of the Business Cycle". Hayek spelled out the Austrian approach in more detail in his book,
published in 1929, an English translation of which appeared in 1933 as Monetary Theory and the Trade Cycle. There he argued for a monetary approach to the
origins of the cycle. In his Prices and Production (1931), Hayek argued that the business cycle resulted from the central bank's inflationary credit expansion
and its transmission over time, leading to a capital misallocation caused by the artificially low interest rates. Hayek claimed that "the past instability of
the market economy is the consequence of the exclusion of the most important regulator of the market mechanism, money, from itself being regulated by the market
process".
</item 10>
=== END ITEM id=e4a2fe861c58d3ff ===
