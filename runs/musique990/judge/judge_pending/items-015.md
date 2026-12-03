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

=== ITEM id=8e08c2c6fe8bc14b ===
Gold sentences and facts:
Sentence 0: The discovery of new maritime trade routes by Western European states allowed them to avoid the Ottoman trade monopoly. The Portuguese discovery of the Cape of Good Hope in 1488 initiated a series of Ottoman-Portuguese naval wars in the Indian Ocean throughout the 16th century. The Somali Muslim Ajuran Empire, allied with the Ottomans, defied the Portuguese economic monopoly in the Indian Ocean by employing a new coinage which followed the Ottoman pattern, thus proclaiming an attitude of economic independence in regard to the Portuguese.
  Fact 0.0: The discovery of new maritime trade routes by Western European states allowed them to avoid the Ottoman trade monopoly.
  Fact 0.1: The Portuguese discovered the Cape of Good Hope in 1488.
  Fact 0.2: The Portuguese discovery of the Cape of Good Hope in 1488 initiated a series of Ottoman-Portuguese naval wars in the Indian Ocean.
  Fact 0.3: The Ottoman-Portuguese naval wars in the Indian Ocean occurred throughout the 16th century.
  Fact 0.4: The Somali Muslim Ajuran Empire was allied with the Ottomans.
  Fact 0.5: The Ajuran Empire defied the Portuguese economic monopoly in the Indian Ocean by employing a new coinage.
  Fact 0.6: The Ajuran Empire's new coinage followed the Ottoman pattern.
  Fact 0.7: The Ajuran Empire's new coinage proclaimed an attitude of economic independence in regard to the Portuguese.
Sentence 1: Myanmar (also known as Burma) is the northwestern-most country of mainland Southeast Asia, bordering China, India, Bangladesh, Thailand and Laos. It lies along the Indian and Eurasian Plates, to the southeast of the Himalayas. To its west is the Bay of Bengal and to its south is the Andaman Sea. It is strategically located near major Indian Ocean shipping lanes.
  Fact 1.0: Myanmar is also known as Burma.
  Fact 1.1: Myanmar is the northwestern-most country of mainland Southeast Asia.
  Fact 1.2: Myanmar borders China, India, Bangladesh, Thailand and Laos.
  Fact 1.3: Myanmar lies along the Indian and Eurasian Plates.
  Fact 1.4: Myanmar lies to the southeast of the Himalayas.
  Fact 1.5: The Bay of Bengal is to the west of Myanmar.
  Fact 1.6: The Andaman Sea is to the south of Myanmar.
  Fact 1.7: Myanmar is strategically located near major Indian Ocean shipping lanes.
Sentence 2: Nam Theun, also known as Khading, is a river in Laos, in Khammouane and Bolikhamsai Provinces. Together with its tributaries Nam One, Nam Noy, and Nam Theun it has total length of and drains an area of . "Nam Theun" is also three options for large dams on the same river, called Nam Theun 1, Nam Theun 1-2 and Nam Theun 2. Nam Theun 2, which was considered the most economic of the three options, is in operation.
  Fact 2.0: Nam Theun is also known as Khading.
  Fact 2.1: Nam Theun is a river in Laos.
  Fact 2.2: Nam Theun is in Khammouane and Bolikhamsai Provinces.
  Fact 2.3: Nam Theun has tributaries Nam One, Nam Noy, and Nam Theun.
  Fact 2.4: Nam Theun and its tributaries have a total length and drain an area, with no figures given for either.
  Fact 2.5: "Nam Theun" also refers to three options for large dams on the same river.
  Fact 2.6: The three dam options are Nam Theun 1, Nam Theun 1-2 and Nam Theun 2.
  Fact 2.7: Nam Theun 2 was considered the most economic of the three options.
  Fact 2.8: Nam Theun 2 is in operation.
Sentence 3: The dynasty regrouped and defeated the Portuguese in 1613 and Siam in 1614. It restored a smaller, more manageable kingdom, encompassing Lower Myanmar, Upper Myanmar, Shan states, Lan Na and upper Tenasserim. The Restored Toungoo kings created a legal and political framework whose basic features would continue well into the 19th century. The crown completely replaced the hereditary chieftainships with appointed governorships in the entire Irrawaddy valley, and greatly reduced the hereditary rights of Shan chiefs. Its trade and secular administrative reforms built a prosperous economy for more than 80 years. From the 1720s onward, the kingdom was beset with repeated Meithei raids into Upper Myanmar and a nagging rebellion in Lan Na. In 1740, the Mon of Lower Myanmar founded the Restored Hanthawaddy Kingdom. Hanthawaddy forces sacked Ava in 1752, ending the 266-year-old Toungoo Dynasty.
  Fact 3.0: The dynasty regrouped and defeated the Portuguese in 1613.
  Fact 3.1: The dynasty defeated Siam in 1614.
  Fact 3.2: The dynasty restored a smaller, more manageable kingdom.
  Fact 3.3: The restored kingdom encompassed Lower Myanmar, Upper Myanmar, Shan states, Lan Na and upper Tenasserim.
  Fact 3.4: The Restored Toungoo kings created a legal and political framework whose basic features would continue well into the 19th century.
  Fact 3.5: The crown completely replaced hereditary chieftainships with appointed governorships in the entire Irrawaddy valley.
  Fact 3.6: The crown greatly reduced the hereditary rights of Shan chiefs.
  Fact 3.7: The dynasty's trade and secular administrative reforms built a prosperous economy for more than 80 years.
  Fact 3.8: From the 1720s onward, the kingdom was beset with repeated Meithei raids into Upper Myanmar.
  Fact 3.9: From the 1720s onward, the kingdom faced a nagging rebellion in Lan Na.
  Fact 3.10: In 1740, the Mon of Lower Myanmar founded the Restored Hanthawaddy Kingdom.
  Fact 3.11: Hanthawaddy forces sacked Ava in 1752.
  Fact 3.12: The sack of Ava in 1752 ended the 266-year-old Toungoo Dynasty.

Retrieved items:
<item 1>
Ban Hinlat
Ban Hinlat is a fishing village in Mounlapamok District, Champasak Province, in southern Laos. It is located near the border with Cambodia.
</item 1>

<item 2>
Pakxan
Paksane, Paksan or Muang Pakxan (Lao ປາກຊັນ) () is a town in Bolikhamsai Province, in western Laos. It is the capital of Paksan District. The Nam Xan River
joins the Mekong River at Paksan on the border with Thailand, opposite Bung Kan. Paksan is well connected to the south of Laos by Route 13.
</item 2>

<item 3>
Thailand
Thailand (/ ˈtaɪlænd / TY - land), officially the Kingdom of Thailand and formerly known as Siam (until 1939 and again from 1946 to 1948), is a country at the
centre of the Indochinese peninsula in Southeast Asia. It is bordered to the north by Myanmar and Laos, to the east by Laos and Cambodia, to the south by the
Gulf of Thailand and Malaysia, and to the west by the Andaman Sea and the southern extremity of Myanmar. Its maritime boundaries include Vietnam in the Gulf of
Thailand to the southeast, and Indonesia and India on the Andaman Sea to the southwest. The capital and largest city is Bangkok. With around 69 million people,
Thailand is the 20th-most - populous country in the world.
</item 3>

<item 4>
Khong District, Laos
Khong is a district ("muang") of Champassack Province in southwestern Laos. The district borders Cambodia in the far south and is famous for the Khonephapheng
Waterfalls and the Si Phan Don (4000 Islands) area.
</item 4>

<item 5>
Route 3 (Laos)
Route 3 is an important link in the north of Laos between China and Thailand. The 197 km route begins in the provincial capital Luang Namtha, Louang Namtha
Province, Laos. It runs southwestwards reaching the provincial capital of Ban Houayxay, Bokeo Province, on river Mekong. On completion of the Fourth Thai-Lao
Friendship Bridge it will end there. China is interested in improving traffic routes to Southeast Asia, to be financed with together with Thailand. China has
the main share in the expansion of highways in Laos. The Laotian section is part of the Kunming–Bangkok Expressway, which is part of the Asian Highway AH3.
</item 5>

<item 6>
Ho Chi Minh trail
Hồ Chí Minh Trail Southeastern Laos Ho Chi Minh Trail, 1967 Type Logistical system Site information Controlled by National Liberation Front Site history Built
1959 -- 1975 In use 1959 -- 1975 Battles / wars Operation Barrel Roll Operation Steel Tiger Operation Tiger Hound Operation Commando Hunt Cambodian Incursion
Operation Lam Son 719 Ho Chi Minh Campaign Operation Left Jab Operation Honorable Dragon Operation Diamond Arrow Project Copper Operation Phiboonpol Operation
Sayasila Operation Bedrock Operation Thao La Operation Black Lion Garrison information Past commanders Võ Bẩm Phan Trọng Tuệ Đồng Sỹ Nguyên Hoàng Thế Thiện
Garrison 5,000 -- 60,000
</item 6>

<item 7>
Somalis
Somali people in the Horn of Africa are divided among different countries (Somalia, Djibouti, Ethiopia, and northeastern Kenya) that were artificially and some
might say arbitrarily partitioned by the former imperial powers. Pan-Somalism is an ideology that advocates the unification of all ethnic Somalis once part of
Somali empires such as the Ajuran Empire, the Adal Sultanate, the Gobroon Dynasty and the Dervish State under one flag and one nation. The Siad Barre regime
actively promoted Pan-Somalism, which eventually led to the Ogaden War between Somalia on one side, and Ethiopia, Cuba and the Soviet Union on the other.
</item 7>

<item 8>
Laotian diaspora
The Laotian diaspora consists of roughly 800,000 (2.5 million estimated 2018 by Seangdao Somsy LHK LLX) people, both descendants of early emigrants from Laos,
as well as more recent refugees who escaped the country following its communist takeover as a result of the Laotian Civil War. The overwhelming majority of
overseas Laotians live in just three countries: Thailand, the United States, and France.
</item 8>

<item 9>
Na Khaulom
Na Khaulom or Ban Na Khaulom is a village in Bolikhamsai Province, in western Laos. It lies in Paksan District, to the east by road from Nong Boua and Paksan
near the border with Thailand.Na Khaulom is the eastern point of the road leading out of Paksan. At Na Khaulom the road splits north-south. The small town of
Borikham lies to the north.
</item 9>

<item 10>
Ottoman Empire
The discovery of new maritime trade routes by Western European states allowed them to avoid the Ottoman trade monopoly. The Portuguese discovery of the Cape of
Good Hope in 1488 initiated a series of Ottoman-Portuguese naval wars in the Indian Ocean throughout the 16th century. The Somali Muslim Ajuran Empire, allied
with the Ottomans, defied the Portuguese economic monopoly in the Indian Ocean by employing a new coinage which followed the Ottoman pattern, thus proclaiming
an attitude of economic independence in regard to the Portuguese.
</item 10>
=== END ITEM id=8e08c2c6fe8bc14b ===

=== ITEM id=95c401dd0cdf8242 ===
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
Literature of East Germany
East German literature is the literature produced in East Germany from the time of the Soviet occupation in 1945 until the end of the communist government in
1990. The literature of this period was heavily influenced by the concepts of socialist realism and controlled by the communist government. As a result, the
literature of the German Democratic Republic (East Germany) was for decades dismissed as nothing more than "Boy meet Tractor literature", but its study is now
considered a legitimate field. Because of its language, the literature is more accessible to western scholars and is considered to be one of the most reliable,
if not the most reliable, sources about East Germany.
</item 1>

<item 2>
André Lichtenberger
André Lichtenberger (29 November 1870, Strasbourg – 23 March 1940, Paris) was a French novelist and sociologist. He held a Doctor of Letters in history. He was
the son of theologian Frédéric Auguste Lichtenberger.
</item 2>

<item 3>
Canton of Zürich
The canton of Zürich ( ) is a Swiss canton in the northeastern part of the country. With a population of (as of ), it is the most populated canton in the
country.. Its capital is the city of Zürich. The official language is German. The local Swiss German dialect, called "Züritüütsch", is commonly spoken. In
English the name of the canton and its capital is often written without an umlaut.
</item 3>

<item 4>
List of territorial entities where German is an official language
Country Population 2014 / 2015 Speakers Notes (native) (second) Germany 81,083,600 74,430,000 (91.8%) 5,600,000 (6.9%) Sole nationwide official language Belgium
11,245,629 73,000 (0.6%) 2,472,746 (22%) De jure nationwide co-official language (majority language only in German speaking community) Austria 8,602,112
7,999,964 (93%) 516,000 (6%) De jure sole nationwide official language Switzerland 8,256,000 5,329,393 (64.6%) 395,000 (5%) Co-official language at federal
level; de jure sole official language in 17, co-official in 4 cantons (out of 26) Luxembourg 562,958 11,000 (2%) 380,000 (67.5%) De jure nationwide co-official
language Liechtenstein 37,370 32,075 (85.8%) 5,200 (13.
</item 4>

<item 5>
Richard Grelling
Richard Grelling was born in Berlin, at that time the capital of Prussia. He studied law but after finishing his studies worked as a writer and dramatist.
</item 5>

<item 6>
Thuringia
In July 2013, there were 41,000 non-Germans by citizenship living in Thuringia (1.9% of the population − among the smallest proportions of any state in
Germany). Nevertheless, the number rose from 33,000 in July 2011, an increase of 24% in only two years. About 4% of the population are migrants (including
persons that already received the German citizenship). The biggest groups of foreigners by citizenship are (as of 2012): Russians (3,100), Poles (3,000),
Vietnamese (2,800), Turks (2,100) and Ukrainians (2,000). The amount of foreigners varies between regions: the college towns Erfurt, Jena, Weimar and Ilmenau
have the highest rates, whereas there are almost no migrants living in the most rural smaller municipalities.
</item 6>

<item 7>
Andreas Zülow
Andreas Zülow (born 23 October 1965 in Ludwigslust) is a retired amateur boxer from East Germany who won a Lightweight gold medal at the 1988 Summer Olympic
Games. He also won the Silver medal at the 1989 World Amateur Boxing Championships in Moscow, and the Bronze medal at the 1986 World Amateur Boxing
Championships in Reno.
</item 7>

<item 8>
Liechtenstein
Liechtenstein is bordered by Switzerland to the west and south and Austria to the east and north. It is Europe's fourth-smallest country, with an area of just
over 160 square kilometres (62 square miles)  and a population of 37,877. Divided into 11 municipalities, its capital is Vaduz, and its largest municipality is
Schaan. It is also the smallest country to border two countries.Economically, Liechtenstein has one of the highest gross domestic products per person in the
world when adjusted for purchasing power parity. It was once known as a billionaire tax haven, but is no longer on any blacklists of uncooperative tax haven
countries (see taxation section).
</item 8>

<item 9>
Switzerland
In 2012, resident foreigners made up 23.3% of the population. Most of these (64%) were from European Union or EFTA countries. Italians were the largest single
group of foreigners with 15.6% of total foreign population. They were closely followed by Germans (15.2%), immigrants from Portugal (12.7%), France (5.6%),
Serbia (5.3%), Turkey (3.8%), Spain (3.7%), and Austria (2%). Immigrants from Sri Lanka, most of them former Tamil refugees, were the largest group among people
of Asian origin (6.3%). Additionally, the figures from 2012 show that 34.7% of the permanent resident population aged 15 or over in Switzerland, i.e. 2,335,000
persons, had an immigrant background. A third of this population (853,000) held Swiss citizenship. Four fifths of persons with an immigration background were
themselves immigrants (first generation foreigners and native-born and naturalised Swiss citizens), whereas one fifth were born in Switzerland (second
generation foreigners and native-born and naturalised Swiss citizens).
</item 9>

<item 10>
The Night in Lisbon
The Night in Lisbon () is a novel by Erich Maria Remarque published in 1962. It revolves around the plight of two German refugees in the opening months of World
War II. One of the refugees relates their story during the course of a single night in Lisbon in 1942. The story he recounts is mainly a romantic one, and also
contains a lot of action with arrests, escapes and near-misses. The novel is realistic, Remarque was himself a German refugee (although the novel is fictional
and only loosely based on the experience of Remarque's friend, novelist Hans Habe), and provides insight into refugee life in Europe during the early days of
the war. The book completed what was known as Remarque’s "emigre trilogy" along with "Flotsam" and "Arch of Triumph". It was Remarque's last completed work.
</item 10>
=== END ITEM id=95c401dd0cdf8242 ===

=== ITEM id=20509217eab78e88 ===
Gold sentences and facts:
Sentence 0: South Central Coast (Vietnamese: Duyên hải Nam Trung Bộ) is one of the regions of Vietnam. It consists of the independent municipality of Đà Nẵng and seven other provinces. The two southern provinces Ninh Thuận and Bình Thuận are sometimes seen as part of the Southeast region.The Paracel Islands (Hoàng Sa District), and Spratly Islands (Trường Sa District), are also part of this region.
  Fact 0.0: South Central Coast (Vietnamese: Duyên hải Nam Trung Bộ) is one of the regions of Vietnam.
  Fact 0.1: South Central Coast consists of the independent municipality of Đà Nẵng and seven other provinces.
  Fact 0.2: The two southern provinces, Ninh Thuận and Bình Thuận, are sometimes seen as part of the Southeast region.
  Fact 0.3: The Paracel Islands (Hoàng Sa District) are part of South Central Coast.
  Fact 0.4: The Spratly Islands (Trường Sa District) are part of South Central Coast.
Sentence 1: The Zone 5 Military Museum (Bao Tang Khu 5) is a military museum located at 3 Duy Tân, Da Nang, Vietnam. It covers all Vietnamese resistance to foreign occupation from the Chinese occupation, the First Indochina War with the French, the Vietnam War and the current standoff with China over the Spratly Islands and the Paracel Islands.
  Fact 1.0: The Zone 5 Military Museum (Bao Tang Khu 5) is a military museum.
  Fact 1.1: The Zone 5 Military Museum is located at 3 Duy Tân, Da Nang, Vietnam.
  Fact 1.2: The Zone 5 Military Museum covers all Vietnamese resistance to foreign occupation from the Chinese occupation.
  Fact 1.3: The Zone 5 Military Museum covers the First Indochina War with the French.
  Fact 1.4: The Zone 5 Military Museum covers the Vietnam War.
  Fact 1.5: The Zone 5 Military Museum covers the current standoff with China over the Spratly Islands and the Paracel Islands.
Sentence 2: Lâm Thao is a rural district of Phú Thọ Province in the Northeast region of Vietnam. As of 2003 the district had a population of 106,610. The district covers an area of 115 km². The district capital lies at Lâm Thao.
  Fact 2.0: Lâm Thao is a rural district of Phú Thọ Province in the Northeast region of Vietnam.
  Fact 2.1: As of 2003, the Lâm Thao district had a population of 106,610.
  Fact 2.2: The Lâm Thao district covers an area of 115 km².
  Fact 2.3: The district capital of Lâm Thao lies at Lâm Thao.

Retrieved items:
<item 1>
A Lưới District
A Lưới is a rural district of Thừa Thiên-Huế Province in the North Central Coast region of Vietnam. It is located west in the highly mountainous area of A Shau
Valley bordering Laos. The population includes many Bru, Hoa and Tà Ôi people. As of 2003 the district had a population of 38,616. The district covers an area
of 1,229 km² and its capital lies at A Lưới, a former French airfield, later used by the Americans in Operation Delaware and then by the North Vietnamese for
courier flights.
</item 1>

<item 2>
Kon Tum Province
Kon Tum Province lies in the Central Highlands region of Vietnam and shares borders with Laos and Cambodia. It has an area of 9,934 square km and a population
of approximately 530,000. The economy is primarily agricultural.
</item 2>

<item 3>
Lâm Đồng Province
Lâm Đồng () is a province located in the Central Highlands () region of Vietnam. Its capital is Da Lat. Lâm Đồng borders Khánh Hòa Province and Ninh Thuận
Province to the east, Đồng Nai Province to the southwest, Bình Thuận Province to the southeast, Đắk Lắk Province to the north, and Đắk Nông Province to the
northwest. It is the only Central Highlands province which does not share its western border with Cambodia.
</item 3>

<item 4>
Lâm Thao District
Lâm Thao is a rural district of Phú Thọ Province in the Northeast region of Vietnam. As of 2003 the district had a population of 106,610. The district covers an
area of 115 km². The district capital lies at Lâm Thao.
</item 4>

<item 5>
Tham Non
Tham Non is a cave to the north of Vang Vieng, Laos. It is located in close proximity to the Nam Song River.
</item 5>

<item 6>
Zone 5 Military Museum, Danang
The Zone 5 Military Museum (Bao Tang Khu 5) is a military museum located at 3 Duy Tân, Da Nang, Vietnam. It covers all Vietnamese resistance to foreign
occupation from the Chinese occupation, the First Indochina War with the French, the Vietnam War and the current standoff with China over the Spratly Islands
and the Paracel Islands.
</item 6>

<item 7>
A Doi
A Doi is a village in south-eastern Laos near the border with Vietnam. It is located in Kaleum District in Sekong Province.
</item 7>

<item 8>
Ho Chi Minh trail
Hồ Chí Minh Trail Southeastern Laos Ho Chi Minh Trail, 1967 Type Logistical system Site information Controlled by National Liberation Front Site history Built
1959 -- 1975 In use 1959 -- 1975 Battles / wars Operation Barrel Roll Operation Steel Tiger Operation Tiger Hound Operation Commando Hunt Cambodian Incursion
Operation Lam Son 719 Ho Chi Minh Campaign Operation Left Jab Operation Honorable Dragon Operation Diamond Arrow Project Copper Operation Phiboonpol Operation
Sayasila Operation Bedrock Operation Thao La Operation Black Lion Garrison information Past commanders Võ Bẩm Phan Trọng Tuệ Đồng Sỹ Nguyên Hoàng Thế Thiện
Garrison 5,000 -- 60,000
</item 8>

<item 9>
Viengthong District, Houaphanh
Viengthong is a district ("muang") of Houaphanh Province in northeastern Laos. It is the gateway to the Nam Et-Phou Louey National Protected Area (NPA), which
is home to a number of endangered species including tigers. The park headquarters are in the town.
</item 9>

<item 10>
Sa Thầy District
Sa Thầy is a rural district of Kon Tum Province in the Central Highlands region of Vietnam. This is a very mountainous district, with many hydro electric dam
projects located along the major rivers. The district has one of the lowest population densities in Vietnam. As of 2003 the district had a population of 29,605.
The district covers an area of 2,412 km². The district capital lies at Sa Thầy.
</item 10>
=== END ITEM id=20509217eab78e88 ===

=== ITEM id=023b87ff7db82345 ===
Gold sentences and facts:
Sentence 0: After having served in the Army, he was appointed in 1756 ambassador in Vienna, to emperor Francis I and to queen Maria Theresa of Hungary. In 1761, he was plenipotentiary to the Augsburg convention.
  Fact 0.0: After having served in the Army, he was appointed in 1756 ambassador in Vienna.
  Fact 0.1: He was ambassador to emperor Francis I.
  Fact 0.2: He was ambassador to queen Maria Theresa of Hungary.
  Fact 0.3: In 1761, he was plenipotentiary to the Augsburg convention.
Sentence 1: Jewish communities were expelled from England in 1290 and from France in 1306. Although some were allowed back into France, most were not, and many Jews emigrated eastwards, settling in Poland and Hungary. The Jews were expelled from Spain in 1492, and dispersed to Turkey, France, Italy, and Holland. The rise of banking in Italy during the 13th century continued throughout the 14th century, fuelled partly by the increasing warfare of the period and the needs of the papacy to move money between kingdoms. Many banking firms loaned money to royalty, at great risk, as some were bankrupted when kings defaulted on their loans.[AE]
  Fact 1.0: Jewish communities were expelled from England in 1290.
  Fact 1.1: Jewish communities were expelled from France in 1306.
  Fact 1.2: Although some were allowed back into France, most were not.
  Fact 1.3: Many Jews emigrated eastwards, settling in Poland and Hungary.
  Fact 1.4: The Jews were expelled from Spain in 1492.
  Fact 1.5: The Jews expelled from Spain dispersed to Turkey, France, Italy, and Holland.
  Fact 1.6: The rise of banking in Italy during the 13th century continued throughout the 14th century.
  Fact 1.7: The rise of Italian banking was fuelled partly by the increasing warfare of the period.
  Fact 1.8: The rise of Italian banking was fuelled partly by the needs of the papacy to move money between kingdoms.
  Fact 1.9: Many banking firms loaned money to royalty, at great risk.
  Fact 1.10: Some banking firms were bankrupted when kings defaulted on their loans.
Sentence 2: Kaliningrad (Russian: Калининград, IPA: (kəljɪnjɪnˈɡrat); former German name: Königsberg; Yiddish: קעניגסבערג, Kenigsberg; Russian: Кёнигсберг, tr. Kyonigsberg; Old Prussian: Twangste, Kunnegsgarbs, Knigsberg) is the administrative center of Kaliningrad Oblast, a Russian exclave between Poland and Lithuania on the Baltic Sea.
  Fact 2.0: Kaliningrad is the administrative center of Kaliningrad Oblast.
  Fact 2.1: Kaliningrad is a Russian exclave between Poland and Lithuania on the Baltic Sea.
  Fact 2.2: Kaliningrad's former German name was Königsberg.
  Fact 2.3: Kaliningrad's Yiddish name was Kenigsberg.
  Fact 2.4: Kaliningrad's Russian names include Калининград and Кёнигсберг.
  Fact 2.5: Kaliningrad's Old Prussian names were Twangste, Kunnegsgarbs, and Knigsberg.
Sentence 3: He was born in Liège, Belgium, to Antoine, comte de Mercy-Argenteau, and entered the diplomatic service of Austria in Paris in the train of Reichsfürst Kaunitz. He became Austrian minister in Turin at the court of King Charles Emmanuel III of Sardinia, in St. Petersburg at the court of Catherine the Great, and then Paris at the court of King Louis XV of France in 1766. In Paris, his first work was to strengthen the alliance between France and Austria, which was cemented in 1770 by the marriage of the dauphin, afterwards Louis XVI, with Archduchess Maria Antonia of Austria, youngest daughter of Empress Maria Theresa, afterwards known as Queen Marie Antoinette. When Louis and Marie Antoinette ascended the throne of France in 1774, Mercy-Argenteau became one of the most powerful personages at the French court due to his influence over Marie-Antoinette, which made her unpopular with the French nobility and French people. He was in Paris during the turbulent years that led up to the French Revolution, and gave powerful aid to the finance ministers Loménie de Brienne and Necker. In 1792, he became governor-general of the Austrian Netherlands, which had just been reduced to obedience by Austria. There, his ability and experience made him a very successful ruler. Although at first in favor of moderate courses, Mercy-Argenteau supported the action of Austria in making war upon its former ally after the outbreak of the French Revolution, and in July 1794, he was appointed Austrian ambassador to Britain, but he died a few days after his arrival in London.
  Fact 3.0: He was born in Liège, Belgium.
  Fact 3.1: His parent was Antoine, comte de Mercy-Argenteau.
  Fact 3.2: He entered the diplomatic service of Austria in Paris in the train of Reichsfürst Kaunitz.
  Fact 3.3: He became Austrian minister in Turin at the court of King Charles Emmanuel III of Sardinia.
  Fact 3.4: He became Austrian minister in St. Petersburg at the court of Catherine the Great.
  Fact 3.5: He became Austrian minister in Paris at the court of King Louis XV of France in 1766.
  Fact 3.6: In Paris, his first work was to strengthen the alliance between France and Austria.
  Fact 3.7: The alliance was cemented in 1770 by the marriage of the dauphin, afterwards Louis XVI, with Archduchess Maria Antonia of Austria.
  Fact 3.8: Maria Antonia was the youngest daughter of Empress Maria Theresa.
  Fact 3.9: Maria Antonia was afterwards known as Queen Marie Antoinette.
  Fact 3.10: When Louis and Marie Antoinette ascended the French throne in 1774, Mercy-Argenteau became one of the most powerful personages at the French court.
  Fact 3.11: His influence over Marie-Antoinette made her unpopular with the French nobility and French people.
  Fact 3.12: He was in Paris during the turbulent years that led up to the French Revolution.
  Fact 3.13: He gave powerful aid to the finance ministers Loménie de Brienne and Necker.
  Fact 3.14: In 1792, he became governor-general of the Austrian Netherlands.
  Fact 3.15: The Austrian Netherlands had just been reduced to obedience by Austria.
  Fact 3.16: His ability and experience made him a very successful ruler of the Austrian Netherlands.
  Fact 3.17: Although at first in favor of moderate courses, he supported Austria's action of making war upon its former ally after the outbreak of the French Revolution.
  Fact 3.18: In July 1794, he was appointed Austrian ambassador to Britain.
  Fact 3.19: He died a few days after his arrival in London.

Retrieved items:
<item 1>
Antoine Jacob
Antoine Jacob was the son of Zacharie Jacob, who was the first to adopt Montfleury as a stage name and had achieved great fame as an actor and playwright
himself. Both were associated with the Hôtel de Bourgogne theatre troupe, an institution supported by King Louis XIV, and Antoine was to marry Marie-Marguerite
de Soulas, daughter of the comedian Floridor in same troupe in 1665.
</item 1>

<item 2>
Huguenots
The revocation forbade Protestant services, required education of children as Catholics, and prohibited emigration. It proved disastrous to the Huguenots and
costly for France. It precipitated civil bloodshed, ruined commerce, and resulted in the illegal flight from the country of hundreds of thousands of
Protestants, many of whom became intellectuals, doctors and business leaders in Britain as well as Holland, Prussia, and South Africa. Four thousand emigrated
to the North American colonies, where they settled in New York and Virginia, especially. The English welcomed the French refugees, providing money from both
government and private agencies to aid their relocation. Those Huguenots who stayed in France became Catholics and were called "new converts".
</item 2>

<item 3>
1939 German ultimatum to Lithuania
Klaipėda (German: Memel), an important seaport in East Prussia, was detached from Germany by Article 28 of the Treaty of Versailles and was governed by the
Allies according to Article 99. France assumed administration of the region while Lithuania continued to lobby for its control, claiming that it should belong
to Lithuania as it had a significant Lithuanian population (see Lithuania Minor) and was that country's only access to the Baltic Sea. Poland also laid claim to
the territory. As the Allies were hesitant to make a decision and it seemed that the region would remain a free state much like the Free City of Danzig,
Lithuania took the initiative and organized the Klaipėda Revolt in January 1923. Soviet Russia and Germany supported the action. The region, as an autonomous
territory with its own parliament (Klaipėda Parliament), was attached to Lithuania. The region covered about 2,400 km² and had a population of approximately
140,000.During the 1920s, Lithuania and Germany maintained a relatively normal relationship as they were united by anti-Polish sentiment.
</item 3>

<item 4>
Ashkenazi Jews
Historical records show evidence of Jewish communities north of the Alps and Pyrenees as early as the 8th and 9th century. By the 11th century Jewish settlers,
moving from southern European and Middle Eastern centers, appear to have begun to settle in the north, especially along the Rhine, often in response to new
economic opportunities and at the invitation of local Christian rulers. Thus Baldwin V, Count of Flanders, invited Jacob ben Yekutiel and his fellow Jews to
settle in his lands; and soon after the Norman Conquest of England, William the Conqueror likewise extended a welcome to continental Jews to take up residence
there. Bishop Rüdiger Huzmann called on the Jews of Mainz to relocate to Speyer. In all of these decisions, the idea that Jews had the know-how and capacity to
jump-start the economy, improve revenues, and enlarge trade seems to have played a prominent role. Typically Jews relocated close to the markets and churches in
town centres, where, though they came under the authority of both royal and ecclesiastical powers, they were accorded administrative autonomy.
</item 4>

<item 5>
Florimond Claude, Comte de Mercy-Argenteau
He was born in Liège, Belgium, to Antoine, comte de Mercy-Argenteau, and entered the diplomatic service of Austria in Paris in the train of Reichsfürst Kaunitz.
He became Austrian minister in Turin at the court of King Charles Emmanuel III of Sardinia, in St. Petersburg at the court of Catherine the Great, and then
Paris at the court of King Louis XV of France in 1766. In Paris, his first work was to strengthen the alliance between France and Austria, which was cemented in
1770 by the marriage of the dauphin, afterwards Louis XVI, with Archduchess Maria Antonia of Austria, youngest daughter of Empress Maria Theresa, afterwards
known as Queen Marie Antoinette. When Louis and Marie Antoinette ascended the throne of France in 1774, Mercy-Argenteau became one of the most powerful
personages at the French court due to his influence over Marie-Antoinette, which made her unpopular with the French nobility and French people.
</item 5>

<item 6>
Middle Ages
Jewish communities were expelled from England in 1290 and from France in 1306. Although some were allowed back into France, most were not, and many Jews
emigrated eastwards, settling in Poland and Hungary. The Jews were expelled from Spain in 1492, and dispersed to Turkey, France, Italy, and Holland. The rise of
banking in Italy during the 13th century continued throughout the 14th century, fuelled partly by the increasing warfare of the period and the needs of the
papacy to move money between kingdoms. Many banking firms loaned money to royalty, at great risk, as some were bankrupted when kings defaulted on their
loans.[AE]
</item 6>

<item 7>
Duchess Marie Antoinette of Mecklenburg
Duchess Marie Antoinette of Mecklenburg-Schwerin, also "Manette" (Marie Antoinette Margarethe Mathilde; 28 May 1884 – 26 October 1944) was the second daughter
of Duke Paul Frederick of Mecklenburg and the Austrian-born Princess Marie of Windisch-Graetz.
</item 7>

<item 8>
Ashkenazi Jews
France's blended Jewish community is typical of the cultural recombination that is going on among Jews throughout the world. Although France expelled its
original Jewish population in the Middle Ages, by the time of the French Revolution, there were two distinct Jewish populations. One consisted of Sephardic
Jews, originally refugees from the Inquisition and concentrated in the southwest, while the other community was Ashkenazi, concentrated in formerly German
Alsace, and speaking mainly Yiddish. The two communities were so separate and different that the National Assembly emancipated them separately in 1790 and 1791.
</item 8>

<item 9>
1939 German ultimatum to Lithuania
In January 1928, after long and difficult negotiations, Germany and Lithuania signed a border treaty, which left Klaipėda on the Lithuanian side. However,
tensions began rising in the 1930s after the Weimar Republic was replaced with Nazi Germany. An especially tense period came in February 1934 when the
Lithuanian government arrested dozens of pro-Nazi activists. In response to these arrests and trials, Germany declared a boycott of Lithuanian agricultural
imports. The boycott caused an economic crisis in Suvalkija (southern Lithuania), where farmers organized violent protests. However, after the plebiscite in
Saar most of the pro-Nazi prisoners received amnesty. In the wake of the amnesties, Lithuanian prestige suffered both abroad and in Klaipėda, allowing Germany
to strengthen its influence in the region.
</item 9>

<item 10>
Huguenots
Prince Louis de Condé, along with his sons Daniel and Osias,[citation needed] arranged with Count Ludwig von Nassau-Saarbrücken to establish a Huguenot
community in present-day Saarland in 1604. The Count supported mercantilism and welcomed technically skilled immigrants into his lands, regardless of their
religion. The Condés established a thriving glass-making works, which provided wealth to the principality for many years. Other founding families created
enterprises based on textiles and such traditional Huguenot occupations in France. The community and its congregation remain active to this day, with
descendants of many of the founding families still living in the region. Some members of this community emigrated to the United States in the 1890s.
</item 10>
=== END ITEM id=023b87ff7db82345 ===

=== ITEM id=a2a8fac1313f6583 ===
Gold sentences and facts:
Sentence 0: Katharine Smith Salisbury (July 8, 1813 – February 1, 1900) was a sister to Joseph Smith and an early convert in the Latter Day Saint movement.
  Fact 0.0: Katharine Smith Salisbury was born on July 8, 1813.
  Fact 0.1: Katharine Smith Salisbury died on February 1, 1900.
  Fact 0.2: Katharine Smith Salisbury was a sister to Joseph Smith.
  Fact 0.3: Katharine Smith Salisbury was an early convert in the Latter Day Saint movement.
Sentence 1: History of Joseph Smith by His Mother is a biography of Joseph Smith, founder of the Latter Day Saint movement, according to his mother, Lucy Mack Smith. It was originally titled Biographical Sketches of Joseph Smith, the Prophet, and His Progenitors for Many Generations and was published by Orson Pratt in Liverpool in 1853.
  Fact 1.0: History of Joseph Smith by His Mother is a biography of Joseph Smith.
  Fact 1.1: Joseph Smith was the founder of the Latter Day Saint movement.
  Fact 1.2: History of Joseph Smith by His Mother is, according to his mother Lucy Mack Smith, a biography of Joseph Smith.
  Fact 1.3: History of Joseph Smith by His Mother was originally titled Biographical Sketches of Joseph Smith, the Prophet, and His Progenitors for Many Generations.
  Fact 1.4: History of Joseph Smith by His Mother was published by Orson Pratt in Liverpool in 1853.

Retrieved items:
<item 1>
Kate Kellaway
The daughter of the Australians Bill and Deborah Kellaway, she is the older sister of the journalist Lucy Kellaway. Both siblings were educated at the Camden
School for Girls, where their mother was a teacher, and at Lady Margaret Hall, Oxford, where Kate Kellaway read English.
</item 1>

<item 2>
Katharine Sergava
Katharine Sergava (July 30, 1910 in Tbilisi, Georgia – November 26, 2005. Married name: Katharine Sergava Sznycer) was an actress and dancer.
</item 2>

<item 3>
Joseph Smith
Joseph Smith Jr. (December 23, 1805 -- June 27, 1844) was an American religious leader and founder of Mormonism and the Latter Day Saint movement. When he was
twenty - four, Smith published the Book of Mormon. By the time of his death fourteen years later, he had attracted tens of thousands of followers and founded a
religious culture that continues to the present.
</item 3>

<item 4>
Katharine Smith Salisbury
Katharine Smith Salisbury (July 8, 1813 – February 1, 1900) was a sister to Joseph Smith and an early convert in the Latter Day Saint movement.
</item 4>

<item 5>
History of Joseph Smith by His Mother
History of Joseph Smith by His Mother is a biography of Joseph Smith, founder of the Latter Day Saint movement, according to his mother, Lucy Mack Smith. It was
originally titled Biographical Sketches of Joseph Smith, the Prophet, and His Progenitors for Many Generations and was published by Orson Pratt in Liverpool in
1853.
</item 5>

<item 6>
Lucy Kennedy
Kennedy grew up in Sandycove, Dublin, the middle child of three girls. Her father is John Kennedy who would later feature alongside his daughter as her pianist
on "The Lucy Kennedy Show".
</item 6>

<item 7>
History of The Church of Jesus Christ of Latter-day Saints
The Church of Jesus Christ of Latter - day Saints traces its origins to western New York, where Joseph Smith, founder of the Latter Day Saint movement, was
raised. Joseph Smith gained a small following in the late 1820s as he was dictating the Book of Mormon, which he said was a translation of words found on a set
of ``golden plates ''that had been buried near his home in western New York by an indigenous American prophet. On April 6, 1830, in western New York, Smith
organized the religion's first legal church entity, the Church of Christ. The church rapidly gained a following, who viewed Smith as their prophet. The main
body of the church moved first to Kirtland, Ohio in the early 1830s, then to Missouri in 1838, where the 1838 Mormon War with other Missouri settlers ensued,
culminating in adherents being expelled from the state under Missouri Executive Order 44 signed by the governor of Missouri. After Missouri, Smith built the
city of Nauvoo, Illinois, near which Smith was killed.
</item 7>

<item 8>
Minnie Cumnock Blodgett
Minnie Cumnock Blodgett (1862–1931) graduated from Vassar College in 1884, later becoming a trustee (1917–1931). She is the mother of Katharine Blodgett Hadley
(VC '20), who was also a Vassar trustee (1942–1954), and was chairman of the Board (1945–1952).
</item 8>

<item 9>
Mary Birdsall
Mary B. Thistlethwaite Birdsall (1828–1894) was born in Pennsylvania to English immigrants. She grew up on a farm near Richmond, Indiana, where she married
Thomas Birdsall in 1848. They had three sons together. She was a journalist, a suffragist, and a temperance worker. She began her journalism career as the
woman's editor at the "Indiana Farmer" newspaper. For about five years she owned "The Lily", a newspaper for women, which she purchased from suffragist Amelia
Bloomer in 1854. She helped organize the second women's rights convention in Indiana. At that Indiana Convention in 1852, she was elected to be secretary for
the newly formed Indiana Woman's Suffrage Association (IWSA), eventually becoming president of the organization. Birdsall was a vice-president at the fourth
National Women's Rights Convention in Cleveland, Ohio, in 1853. She was among the first three women to address the Indiana legislature to present the 1859
Women's Rights Petition, speaking for a half-hour in support of women's suffrage.
</item 9>

<item 10>
Susan Banks
Kristen's attempt to force Susan into giving the child back ends with the death of Susan's identical sister, Penelope Kent. Fearing she'll be charged with
murder, Kristen pretends to be Susan and is forced to marry Susan's boyfriend, Edmund Crumb (Adam Caine). In the meantime, ``Susan ''and Edmund go on a
honeymoon and Laura is arrested for Kristen's murder. Edmund admits to Kristen's`` murder'' and they soon run into the real Susan who explains that Kristen sold
her into a harem; it is then revealed that the dead person was Susan's other sibling, Penelope Kent. To get revenge against Kristen, Susan exchanges her freedom
for Kristen to be sold to the harem.
</item 10>
=== END ITEM id=a2a8fac1313f6583 ===

=== ITEM id=dbc6b614abbf23bf ===
Gold sentences and facts:
Sentence 0: He and his older brother, Brandon R. MacDuff (born 1954), a 1972 graduate of Blair High School, have formed Oakdale Pictures, a production company in Reno.
  Fact 0.0: Dana MacDuff has an older brother named Brandon R. MacDuff.
  Fact 0.1: Brandon R. MacDuff was born in 1954.
  Fact 0.2: Brandon R. MacDuff graduated in 1972 from Blair High School.
  Fact 0.3: Dana MacDuff and Brandon R. MacDuff have formed Oakdale Pictures.
  Fact 0.4: Oakdale Pictures is a production company in Reno.
Sentence 1: He was born in Pasadena, California, to the actor Tyler MacDuff and the former Beverlie May Anderson (born 1930), who divorced in 1961. He is named for his father's close friend, the actor Dana Andrews. He graduated in 1974 from Blair International Baccalaureate School in Pasadena. Like his father, Dana MacDuff served in the United States Navy, having been on active duty from 1974–1977. He then worked as a page at the American Broadcasting Company. After working in features for a time, he accepted a position as a floor and stage manager with the BBC in Belfast, Northern Ireland. He returned to Hollywood in 1995 to produce films.
  Fact 1.0: Dana MacDuff was born in Pasadena, California.
  Fact 1.1: Dana MacDuff's parents are the actor Tyler MacDuff and the former Beverlie May Anderson.
  Fact 1.2: Beverlie May Anderson was born in 1930.
  Fact 1.3: Dana MacDuff's parents divorced in 1961.
  Fact 1.4: Dana MacDuff is named for his father's close friend, the actor Dana Andrews.
  Fact 1.5: Dana MacDuff graduated in 1974 from Blair International Baccalaureate School in Pasadena.
  Fact 1.6: Like his father, Dana MacDuff served in the United States Navy.
  Fact 1.7: Dana MacDuff was on active duty in the Navy from 1974–1977.
  Fact 1.8: Dana MacDuff then worked as a page at the American Broadcasting Company.
  Fact 1.9: After working in features for a time, Dana MacDuff accepted a position as a floor and stage manager with the BBC in Belfast, Northern Ireland.
  Fact 1.10: Dana MacDuff returned to Hollywood in 1995 to produce films.

Retrieved items:
<item 1>
Edward Cochrane McLean
Born on October 16, 1903, in Hoosick Falls, New York, McLean received an Artium Baccalaureus degree from Williams College in 1924 and a Bachelor of Laws from
Harvard Law School in 1929. While at Harvard, he served on the "Harvard Law Review" with Lee Pressman and knew Alger Hiss. (In the mid-1930s, both Pressman and
Hiss became members of the Ware Group, a Soviet underground apparatus founded by Harold Ware, succeeded by Whittaker Chambers).
</item 1>

<item 2>
USS MacLeish (DD-220)
USS "MacLeish" (DD-220/AG-87) was a "Clemson"-class destroyer in the United States Navy during World War II. She was named for Lieutenant Kenneth MacLeish.
</item 2>

<item 3>
Dana MacDuff
He and his older brother, Brandon R. MacDuff (born 1954), a 1972 graduate of Blair High School, have formed Oakdale Pictures, a production company in Reno.
</item 3>

<item 4>
Ranald MacDonald of Smerby
Ranald MacDonald of Smerby, also known as Ranald MacJames () was a son of James MacDonald, 6th of Dunnyveg and Agnes Campbell, daughter of Colin Campbell, 3rd
Earl of Argyll. He was granted Smerby Castle from his father. He was a hostage for the good behaviour of his family together with his nephew James held by Sir
Lachlan Mor Maclean. He was in charge of the garrison of troops within Loch Gorm Castle and surrendered the castle to Sir John Campbell of Cawdor on 28 January
1615. Ranald died in 1616, and was buried at Saddell Abbey.
</item 4>

<item 5>
Donald Alexander MacKinnon
Donald Alexander MacKinnon (22 February 1863 – 20 April 1928) was a Canadian teacher, lawyer, politician, author, and the eighth Lieutenant Governor of Prince
Edward Island from 1904 to 1910.
</item 5>

<item 6>
Lyall Stuart Scott
Lyall Stuart Scott was educated at the High School of Glasgow and Strathallan School, Perthshire; graduating from the University of Glasgow in 1943. Thereafter,
he joined the Royal Army Medical Corps, serving in Italy and Austria, where he was appointed Deputy Assistant Director of Medical Services for the Eighth Army.
</item 6>

<item 7>
Ralph W. Tyler
Ralph W. Tyler (1902–1994) was an American educator who worked in the field of assessment and evaluation. He served on or advised a number of bodies that set
guidelines for the expenditure of federal funds and influenced the underlying policy of the Elementary and Secondary Education Act of 1965. Tyler chaired the
committee that developed the National Assessment of Educational Progress (NAEP). He has been called by some as "the father of educational evaluation and
assessment".
</item 7>

<item 8>
Albert Tyler (biologist)
Tyler was born in Brooklyn, New York. He attended Columbia University majoring in chemistry. When he started graduate studies he took interest in the work of
Thomas Hunt Morgan. Morgan took Tyler, and several other graduate students and research fellows with him, to the California Institute of Technology when he was
hired to establish the new Division of Biology. Tyler completed his Ph.D. studies on reproductive biology and was appointed to the faculty at Caltech.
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
Jack McFarland
In season three, Jack undertakes a search for his biological father, which ends when he discovers that his father died several years back. Jack does, however,
meet Elliot (Michael Angarano), his own biological son, whom he fathered by depositing at a sperm bank as a teenager so that he could buy a leather jacket. He
later discovers that the boy's mother Bonnie (Rosie O'Donnell) is a lesbian; she was a nurse at the sperm bank who stole Jack's deposit and was inseminated with
it.
</item 10>

<item 11>
Roy MacSkimming
Born in Ottawa, Ontario and educated at the University of Toronto, MacSkimming broke into book publishing in 1964 at Clarke, Irwin and later co-founded New
Press, one of Canada's leading small presses of the 1970s. He has been books editor and literary columnist at "The Toronto Star", and has contributed to a
number of newspapers and periodicals, including "The Globe and Mail", "The Ottawa Citizen", "Maclean's" and "Saturday Night". MacSkimming has served as
publishing officer with the Canada Council for the Arts, and policy director of the Association of Canadian Publishers.
</item 11>

<item 12>
Dana MacDuff
He was born in Pasadena, California, to the actor Tyler MacDuff and the former Beverlie May Anderson (born 1930), who divorced in 1961. He is named for his
father's close friend, the actor Dana Andrews. He graduated in 1974 from Blair International Baccalaureate School in Pasadena. Like his father, Dana MacDuff
served in the United States Navy, having been on active duty from 1974–1977. He then worked as a page at the American Broadcasting Company. After working in
features for a time, he accepted a position as a floor and stage manager with the BBC in Belfast, Northern Ireland. He returned to Hollywood in 1995 to produce
films.
</item 12>

<item 13>
Macduff (Macbeth)
After Macbeth slays the young Siward, Macduff charges into the main castle and confronts Macbeth. Although Macbeth believes that he can not be killed by any man
born of a woman, he soon learns that Macduff was ``from his mother's womb / Untimely ripped ''(5.10. 15 -- 16). The two fight, and Macduff slays Macbeth
offstage. Macduff ultimately presents Macbeth's head to Malcolm, hailing him as king and calling on the other thanes to declare their allegiance with him (5.11.
20 -- 25).
</item 13>

<item 14>
Douglas Fairbairn
Born Douglas Behl in Elmira, New York, to Jean Melissa "Missy" (née Fairbairn) and Martin E. Behl. His father was born in Westphalen, Germany, and came to
America as a toddler. His mother was born in Huntsville, Ontario, Canada. His parents moved around a lot, married in Cleveland, Ohio in 1918, they lived in
Pennsylvania, New York, and New Jersey. His parents got a divorce when he was a child and he never saw his father again. (His father moved back to New York City
and later died in Santa Barbara, California in 1967.) His mother later remarried, to Wesley Hibbard Bunce, and they moved to Coconut Grove, Florida in 1938.
After going by Douglas Bunce for a time, although not officially, he legally changed his last name to his mother's maiden name in 1955.
</item 14>

<item 15>
Philip Child
Born in Hamilton, Ontario, the son of William Addison Child and Elizabeth Helen (Harvey) Child graduated from Ridley College, St. Catharines in 1915 and then
studied at Trinity College where he received a Bachelor of Arts degree after serving during World War I. He received a Bachelor of Arts degree from Christ's
College, Cambridge in 1921 and received a Master of Arts and Ph.D. from Harvard University. He was a journalist and taught for a time at the University of
British Columbia while writing several novels. In 1942, he became a professor at Trinity College eventually becoming Chancellor's Professor of English.
</item 15>

<item 16>
William Coperthwaite
William Coperthwaite attended Bowdoin College in Brunswick, Maine, where he majored in art history. His extra-curricular activities included track and pole
vaulting, and he served as vice-president of the Outing Club. He later enrolled in the innovative Putney Graduate School of Teacher Education (Antioch
University New England) Master's degree program and in 1972 was awarded a Ph.D in education from Harvard University. Coperthwaite's Harvard research examined
the process of instructing groups of students on yurt construction. His dissertation was on native Alaskan culture. One of the many yurts he built leading
student groups (in 1976 on the new campus of World College West in Marin County, California) became the subject of a student-composed song; "Yurt Fever". Its
final verse concluded with "...a person can stray all over the place, but a Yurt is always a round".
</item 16>

<item 17>
Kate Kellaway
The daughter of the Australians Bill and Deborah Kellaway, she is the older sister of the journalist Lucy Kellaway. Both siblings were educated at the Camden
School for Girls, where their mother was a teacher, and at Lady Margaret Hall, Oxford, where Kate Kellaway read English.
</item 17>

<item 18>
Frank Boyden
Frank Boyden attended Amherst College, and graduated with the class of 1902. Soon after graduation Boyden secured a position as headmaster of Deerfield Academy,
at that time a public school, largely financed by the town of Deerfield, with an enrollment of fourteen boys and girls. Boyden's style of leadership was
characterized by strong personal relations with the boys, largely built through competitive sports teams. His mentorship of students became the characteristic
elan of the school. Boyden kept his desk in the hallway of the Main Building so as to keep the pulse of the school. As headmaster, he became known for taking in
students who had been expelled from other schools. Boyden, who had seen his work at the school as a steppingstone to law school, remained the school's
headmaster for sixty-six years. Through the years Deerfield joined the ranks of elite private schools such as Exeter and Andover.
</item 18>

<item 19>
USS Macdonough (DD-351)
The third USS "Macdonough" (DD-351) was a "Farragut"-class destroyer in the United States Navy during World War II. She was named for Thomas Macdonough.
</item 19>

<item 20>
David Gardiner Tyler
David Gardiner Tyler (July 12, 1846 – September 5, 1927), was a U.S. Democratic Party politician and the ninth child and fourth son of John Tyler, the tenth
President of the United States.
</item 20>
=== END ITEM id=dbc6b614abbf23bf ===

=== ITEM id=d8b3ad8508abfdeb ===
Gold sentences and facts:
Sentence 0: To compete with the popular Family Computer in Japan, NEC Home Electronics launched the PC Engine in 1987, and Sega Enterprises followed suit with the Mega Drive in 1988. The two platforms were later launched in North America in 1989 as the TurboGrafx-16 and the Genesis respectively. Both systems were built on 16-bit architectures and offered improved graphics and sound over the 8-bit NES. However, it took several years for Sega's system to become successful. Nintendo executives were in no rush to design a new system, but they reconsidered when they began to see their dominance in the market slipping.
  Fact 0.0: NEC Home Electronics launched the PC Engine in 1987 to compete with the popular Family Computer in Japan.
  Fact 0.1: Sega Enterprises followed suit with the Mega Drive in 1988.
  Fact 0.2: The PC Engine and the Mega Drive were later launched in North America in 1989 as the TurboGrafx-16 and the Genesis respectively.
  Fact 0.3: Both the PC Engine and the Mega Drive were built on 16-bit architectures.
  Fact 0.4: Both systems offered improved graphics and sound over the 8-bit NES.
  Fact 0.5: It took several years for Sega's system to become successful.
  Fact 0.6: Nintendo executives were in no rush to design a new system.
  Fact 0.7: Nintendo executives reconsidered when they began to see their dominance in the market slipping.
Sentence 1: NFL is a 1989 football video game, developed by Atlus and published by LJN exclusively for the Nintendo Entertainment System.
  Fact 1.0: NFL is a 1989 football video game.
  Fact 1.1: NFL was developed by Atlus.
  Fact 1.2: NFL was published by LJN.
  Fact 1.3: NFL was published exclusively for the Nintendo Entertainment System.
Sentence 2: Professional sports teams in Southern California include teams from the NFL (Los Angeles Rams, San Diego Chargers); NBA (Los Angeles Lakers, Los Angeles Clippers); MLB (Los Angeles Dodgers, Los Angeles Angels of Anaheim, San Diego Padres); NHL (Los Angeles Kings, Anaheim Ducks); and MLS (LA Galaxy).
  Fact 2.0: Professional sports teams in Southern California include the NFL teams Los Angeles Rams and San Diego Chargers.
  Fact 2.1: Professional sports teams in Southern California include the NBA teams Los Angeles Lakers and Los Angeles Clippers.
  Fact 2.2: Professional sports teams in Southern California include the MLB teams Los Angeles Dodgers, Los Angeles Angels of Anaheim, and San Diego Padres.
  Fact 2.3: Professional sports teams in Southern California include the NHL teams Los Angeles Kings and Anaheim Ducks.
  Fact 2.4: Professional sports teams in Southern California include the MLS team LA Galaxy.
Sentence 3: The Nintendo Entertainment System (also abbreviated as NES) is an 8-bit home video game console that was developed and manufactured by Nintendo. It was initially released in Japan as the Family Computer (Japanese: ファミリーコンピュータ, Hepburn: Famirī Konpyūta?) (also known by the portmanteau abbreviation Famicom (ファミコン, Famikon?) and abbreviated as FC) on July 15, 1983, and was later released in North America during 1985, in Europe during 1986, and Australia in 1987. In South Korea, it was known as the Hyundai Comboy (현대 컴보이 Hyeondae Keomboi) and was distributed by SK Hynix which then was known as Hyundai Electronics. It was succeeded by the Super Nintendo Entertainment System.
  Fact 3.0: The Nintendo Entertainment System, also abbreviated as NES, is an 8-bit home video game console.
  Fact 3.1: Nintendo developed and manufactured the Nintendo Entertainment System.
  Fact 3.2: The NES was initially released in Japan as the Family Computer on July 15, 1983.
  Fact 3.3: The Family Computer was also known by the portmanteau abbreviation Famicom and abbreviated as FC.
  Fact 3.4: The NES was later released in North America during 1985.
  Fact 3.5: The NES was released in Europe during 1986.
  Fact 3.6: The NES was released in Australia in 1987.
  Fact 3.7: In South Korea, the NES was known as the Hyundai Comboy.
  Fact 3.8: In South Korea, the Hyundai Comboy was distributed by SK Hynix, which was then known as Hyundai Electronics.
  Fact 3.9: The NES was succeeded by the Super Nintendo Entertainment System.

Retrieved items:
<item 1>
History of the Los Angeles Rams
The Los Angeles Rams are a professional American football team that play in the National Football League (NFL). The Rams franchise was founded in 1936 as the
Cleveland Rams in the short - lived second American Football League before joining the NFL the next year. In 1946, the franchise moved to Los Angeles. The Rams
franchise remained in the metro area until 1994, when they moved to St. Louis, and were known as the St. Louis Rams from 1995 to 2015. The Rams franchise
returned to Los Angeles in 2016. This article chronicles the franchise's history during their time in Los Angeles, from playing at the Los Angeles Memorial
Coliseum between 1946 and 1979, to playing at Anaheim Stadium (now known as Angel Stadium of Anaheim) in Anaheim from 1980 to 1994, and its return to Southern
California beginning with the 2016 season.
</item 1>

<item 2>
Genesis Motor
Genesis Motors is the luxury vehicle division of the South Korean vehicle manufacturer Hyundai Motor Group. Initially envisioned along with the plan for
Hyundai's new luxury sedan Hyundai Genesis in 2004, the Genesis brand was officially announced as a standalone marque on 4 November 2015.
</item 2>

<item 3>
Super Nintendo Entertainment System
During the NES era, Nintendo maintained exclusive control over titles released for the system—the company had to approve every game, each third-party developer
could only release up to five games per year (but some third parties got around this by using different names, for example Konami's "Ultra Games" brand), those
games could not be released on another console within two years, and Nintendo was the exclusive manufacturer and supplier of NES cartridges. However,
competition from Sega's console brought an end to this practice; in 1991, Acclaim began releasing games for both platforms, with most of Nintendo's other
licensees following suit over the next several years; Capcom (which licensed some games to Sega instead of producing them directly) and Square were the most
notable holdouts.
</item 3>

<item 4>
Super Nintendo Entertainment System
The rivalry between Nintendo and Sega resulted in what has been described as one of the most notable console wars in video game history, in which Sega
positioned the Genesis as the "cool" console, with more mature titles aimed at older gamers, and edgy advertisements that occasionally attacked the competition.
Nintendo however, scored an early public relations advantage by securing the first console conversion of Capcom's arcade classic Street Fighter II for SNES,
which took over a year to make the transition to Genesis. Despite the Genesis's head start, much larger library of games, and lower price point, the Genesis
only represented an estimated 60% of the American 16-bit console market in June 1992, and neither console could maintain a definitive lead for several years.
Donkey Kong Country is said to have helped establish the SNES's market prominence in the latter years of the 16-bit generation, and for a time, maintain against
the PlayStation and Saturn. According to Nintendo, the company had sold more than 20 million SNES units in the U.S. According to a 2014 Wedbush Securities
report based on NPD sales data, the SNES ultimately outsold the Genesis in the U.S. market.
</item 4>

<item 5>
Southern California
Professional sports teams in Southern California include teams from the NFL (Los Angeles Rams, San Diego Chargers); NBA (Los Angeles Lakers, Los Angeles
Clippers); MLB (Los Angeles Dodgers, Los Angeles Angels of Anaheim, San Diego Padres); NHL (Los Angeles Kings, Anaheim Ducks); and MLS (LA Galaxy).
</item 5>

<item 6>
World Series Baseball (video game)
Sega Sports' World Series Baseball, or simply World Series Baseball, is a sports game developed by BlueSky Software and published by Sega for the Genesis/Mega
Drive and Game Gear. It is the first game in the series and was originally released in 1994. A version for the Sega 32X, "World Series Baseball starring Deion
Sanders", would follow in 1995.
</item 6>

<item 7>
NFL (video game)
NFL is a 1989 football video game, developed by Atlus and published by LJN exclusively for the Nintendo Entertainment System.
</item 7>

<item 8>
Super Bowl
Super Bowl The generic Super Bowl logo used since Super Bowl XLV in 2011, showcasing the Vince Lombardi Trophy. First played January 15, 1967; 51 years ago
(1967 - 01 - 15) Trophy Vince Lombardi Trophy Recent and upcoming games 2017 season Super Bowl LII U.S. Bank Stadium (February 4, 2018) 2018 season Super Bowl
LIII Mercedes - Benz Stadium (February 3, 2019)
</item 8>

<item 9>
Sega Genesis
The Sega Genesis, known as the Mega Drive in regions outside of North America, is a 16 - bit home video game console developed and sold by Sega. The Genesis was
Sega's third console and the successor to the Master System. Sega released the console as the Mega Drive in Japan in 1988, followed by North America as the
Genesis in 1989. In 1990, the console was distributed as the Mega Drive by Virgin Mastertronic in Europe, Ozisoft in Australasia, and Tectoy in Brazil. In South
Korea, the systems were distributed by Samsung as the Super Gam * Boy and later the Super Aladdin Boy.
</item 9>

<item 10>
Super Nintendo Entertainment System
To compete with the popular Family Computer in Japan, NEC Home Electronics launched the PC Engine in 1987, and Sega Enterprises followed suit with the Mega
Drive in 1988. The two platforms were later launched in North America in 1989 as the TurboGrafx-16 and the Genesis respectively. Both systems were built on
16-bit architectures and offered improved graphics and sound over the 8-bit NES. However, it took several years for Sega's system to become successful. Nintendo
executives were in no rush to design a new system, but they reconsidered when they began to see their dominance in the market slipping.
</item 10>
=== END ITEM id=d8b3ad8508abfdeb ===
