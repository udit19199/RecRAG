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

=== ITEM id=95ae36af9e23bd2a ===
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
Piang Luang
Piang Luang () is a "tambon" (subdistrict) of Wiang Haeng District, in Chiang Mai Province, Thailand. In 2005 it had a total population of 16,757 people. The
"tambon" contains 9 villages. The town lies near the border with Shan State, Burma.
</item 1>

<item 2>
Sa Thầy District
Sa Thầy is a rural district of Kon Tum Province in the Central Highlands region of Vietnam. This is a very mountainous district, with many hydro electric dam
projects located along the major rivers. The district has one of the lowest population densities in Vietnam. As of 2003 the district had a population of 29,605.
The district covers an area of 2,412 km². The district capital lies at Sa Thầy.
</item 2>

<item 3>
A Doi
A Doi is a village in south-eastern Laos near the border with Vietnam. It is located in Kaleum District in Sekong Province.
</item 3>

<item 4>
Nam Khan
Nam Khan is a river in Laos. It flows through Luang Prabang. It is a major tributary of the river Mekong, with which it joins at Luang Prabang.
</item 4>

<item 5>
South Central Coast
South Central Coast (Vietnamese: Duyên hải Nam Trung Bộ) is one of the regions of Vietnam. It consists of the independent municipality of Đà Nẵng and seven
other provinces. The two southern provinces Ninh Thuận and Bình Thuận are sometimes seen as part of the Southeast region.The Paracel Islands (Hoàng Sa
District), and Spratly Islands (Trường Sa District), are also part of this region.
</item 5>

<item 6>
Muang Kham, Chiang Rai
Muang Kham () is a village and "tambon" (subdistrict) of Phan District, in Chiang Rai Province, Thailand. In 2005 it had a total population of 8837 people. The
"tambon" contains 17 villages.
</item 6>

<item 7>
Kon Tum Province
Kon Tum Province lies in the Central Highlands region of Vietnam and shares borders with Laos and Cambodia. It has an area of 9,934 square km and a population
of approximately 530,000. The economy is primarily agricultural.
</item 7>

<item 8>
Lâm Thao District
Lâm Thao is a rural district of Phú Thọ Province in the Northeast region of Vietnam. As of 2003 the district had a population of 106,610. The district covers an
area of 115 km². The district capital lies at Lâm Thao.
</item 8>

<item 9>
Xe Kaman River
The Xe Kaman is a river of southeastern Laos. It flows through the Dong Ampham National Biodiversity Conservation Area of Attapeu Province. The river is known
to have populations of dolphins. The area is being destroyed by a dam being built on the river. The village of Ban Hin Dam lies on the river and is where boat
trips are launched.
</item 9>

<item 10>
Viengthong District, Houaphanh
Viengthong is a district ("muang") of Houaphanh Province in northeastern Laos. It is the gateway to the Nam Et-Phou Louey National Protected Area (NPA), which
is home to a number of endangered species including tigers. The park headquarters are in the town.
</item 10>

<item 11>
Tham Non
Tham Non is a cave to the north of Vang Vieng, Laos. It is located in close proximity to the Nam Song River.
</item 11>

<item 12>
Ban Hinlat
Ban Hinlat is a fishing village in Mounlapamok District, Champasak Province, in southern Laos. It is located near the border with Cambodia.
</item 12>

<item 13>
Ban Kenpha
Ban Kenpha is a village in Houaphanh Province, northeastern Laos. It is to the northeast of Vieng Kham, not far from Muang Xon.
</item 13>

<item 14>
Ban Pakpo
Ban Pakpo, also Pak Pok or Pakpo, is a village in Vientiane Province, Laos. It is located north along Route 13 from Vang Vieng, not far from the eastern bank of
the Nam Song River. To the northwest of the village is the Tham Pha Thao cave and the Tham Sang Triangle of four caves.
</item 14>

<item 15>
Ban Nampo
Ban Nampo is a village in Vientiane Province, Laos. It is located north along Route 13 from Vang Vieng, not far from the eastern bank of the Nam Song River. The
Nam Po River flows into the Nam Song to the south. To the north is the village of Pak Pok.
</item 15>

<item 16>
Bang Bon District
Bang Bon (Thai: บางบอน, pronounced [bāːŋ bɔ̄ːn]) is one of the 50 districts (khet) of Bangkok, Thailand. Its neighbours, clockwise from north, are Bang Khae,
Phasi Charoen, Chom Thong, and Bang Khun Thian districts of Bangkok, Mueang Samut Sakhon District and Krathum Baen District of Samut Sakhon Province, and Nong
Khaem District of Bangkok.
</item 16>

<item 17>
Sepon mine
The Sepon mine is one of the largest gold mines in Laos and in the world. The mine is located in the south of the country in Savannakhet Province. The mine has
estimated reserves of 7.65 million oz of gold.
</item 17>

<item 18>
Doi Chiang Dao
Doi Chiang Dao (, ), also known as Doi Luang Chiang Dao (, ), is a 2,175 m high mountain in Chiang Dao District of Chiang Mai Province, Thailand. It is one of
the highest peaks of the Daen Lao Range on the Thai side of the border.
</item 18>

<item 19>
Khong District, Laos
Khong is a district ("muang") of Champassack Province in southwestern Laos. The district borders Cambodia in the far south and is famous for the Khonephapheng
Waterfalls and the Si Phan Don (4000 Islands) area.
</item 19>

<item 20>
Phú Lương (mountain)
Phu Luong is a mountain in Vietnam. It has an elevation of above sea level. With a topographic prominence of it is the fourth most prominent peak in Indochina
(comprising Vietnam, Laos, and Cambodia). Phu Luong is located within the Sơn La Province of Vietnam.
</item 20>

<item 21>
Nam Nao National Park
Nam Nao National Park is a protected area in Nam Nao District, Phetchabun Province in northern Thailand. It is east of Lom Sak District.
</item 21>

<item 22>
Route 3 (Laos)
Route 3 is an important link in the north of Laos between China and Thailand. The 197 km route begins in the provincial capital Luang Namtha, Louang Namtha
Province, Laos. It runs southwestwards reaching the provincial capital of Ban Houayxay, Bokeo Province, on river Mekong. On completion of the Fourth Thai-Lao
Friendship Bridge it will end there. China is interested in improving traffic routes to Southeast Asia, to be financed with together with Thailand. China has
the main share in the expansion of highways in Laos. The Laotian section is part of the Kunming–Bangkok Expressway, which is part of the Asian Highway AH3.
</item 22>

<item 23>
Nahe mine
The Nahe mine is a large potash mine located in southern Laos in Khammouane Province. Nahe represents one of the largest potash reserves in Laos having
estimated reserves of 226 million tonnes of ore grading 17.5% potassium chloride.
</item 23>

<item 24>
Thailand
Thailand (/ ˈtaɪlænd / TY - land), officially the Kingdom of Thailand and formerly known as Siam (until 1939 and again from 1946 to 1948), is a country at the
centre of the Indochinese peninsula in Southeast Asia. It is bordered to the north by Myanmar and Laos, to the east by Laos and Cambodia, to the south by the
Gulf of Thailand and Malaysia, and to the west by the Andaman Sea and the southern extremity of Myanmar. Its maritime boundaries include Vietnam in the Gulf of
Thailand to the southeast, and Indonesia and India on the Andaman Sea to the southwest. The capital and largest city is Bangkok. With around 69 million people,
Thailand is the 20th-most - populous country in the world.
</item 24>

<item 25>
Minhla, Bago
Minhla is a town and seat of Minhla Township, Tharrawaddy District, in the Bago Region of southern-central Myanmar. It lies approximately 20 kilometres south of
Okpho off National Highway 2. It is located roughly 155 kilometres north of Yangon. Its population in 1908 was 2553. Minhla was occupied during the Third
Anglo-Burmese War.
</item 25>

<item 26>
Thailand
Thailand (/ ˈtaɪlænd / TY - land), officially the Kingdom of Thailand and formerly known as Siam, is a country at the center of the Southeast Asian Indochinese
peninsula composed of 76 provinces. At 513,120 km (198,120 sq mi) and over 68 million people, Thailand is the world's 50th largest country by total area and the
21st-most - populous country. The capital and largest city is Bangkok, a special administrative area. Thailand is bordered to the north by Myanmar and Laos, to
the east by Laos and Cambodia, to the south by the Gulf of Thailand and Malaysia, and to the west by the Andaman Sea and the southern extremity of Myanmar. Its
maritime boundaries include Vietnam in the Gulf of Thailand to the southeast, and Indonesia and India on the Andaman Sea to the southwest. Although nominally a
constitutional monarchy and parliamentary democracy, the most recent coup in 2014 established a de facto military dictatorship.
</item 26>

<item 27>
Cả River
The Cả River (Laotian: Nam Khan, Vietnamese: Sông Cả or better known as sông Lam or Lam River wikt:蓝) is a river in mainland Southeast Asia. It originates in
the Loi Mountains of Laos, crossing Laos's Xiangkhouang Province, Vietnam's Nghệ An and Hà Tĩnh provinces and empties into the Gulf of Tonkin, on the North
Central Coast of Vietnam, after a 512 km journey. The Cả River zone is classified as 300 km by the Vietnam Geographical Survey. The Bến Thủy bridge, crossing
into Bến Thủy, Vinh, crosses the Cả River on its Cửa Hội estuary.
</item 27>

<item 28>
Lâm Quang Thi
Lieutenant General Lâm Quang Thi (born 1932) was a senior military officer in the Army of the Republic of Vietnam during the Vietnam War.
</item 28>

<item 29>
Khong Island
Khong Island or Don Khong is the largest island and the seat of administration in the Si Phan Don riverine archipelago located in the Mekong River, Khong
District, Champasak Province, southern Laos.
</item 29>

<item 30>
Museum of Trade Ceramics
The Museum of Trade Ceramics is located in Hoi An, central Vietnam. It is a museum showcasing the origins and history of the town and the region in the context
of historic trade and relationships with foreign nations such as China, India, Japan, the Philippines and Thailand. The building housing the museum is itself an
attractively restored traditional wooden house of Hoi An's old quarter, which, on account of design similarity and a historically significant local Japanese
trading community, is likened to those of Kyoto.
</item 30>

<item 31>
A Don
A Don is a village in south-eastern Laos near the border with Vietnam. It is located in Kaleum District in Sekong Province.
</item 31>

<item 32>
History of Vietnam
In 207 BC, Qin warlord Triệu Đà (pinyin: Zhao Tuo) established his own independent kingdom in present - day Guangdong / Guangxi area. He proclaimed his new
kingdom as Nam Việt (pinyin: Nanyue), starting the Triệu dynasty. Triệu Đà later appointed himself a commandant of central Guangdong, closing the borders and
conquering neighboring districts and titled himself ``King of Nam Viet ''In 179 BC, he defeated King An Dương Vương and annexed Âu Lạc.
</item 32>

<item 33>
A Magne
A Magne is a village in south-eastern Laos near the border with Vietnam. It is located in Sa Mouay District in Saravane Province.
</item 33>

<item 34>
Northeast (Vietnam)
The northern part junction with Vietnam-China border are the plateau (highland) turns from west to east are: Bắc Hà, Quản Bạ, Đồng Văn. Two first plateau has an
average elevation of 1000-1200m. Đồng Văn Plateau is 1600m. River and stream flowing through the plateau created a long and deep canyons. There are also some
small plain, which is Thất Khê, Lạng Sơn, Lộc Bình, Cao Bằng.
</item 34>

<item 35>
That Dam
That Dam (Lao ທາດດຳ, meaning Black Stupa) is a large stupa located in Vientiane, Laos. Many Laotians believe it is inhabited by a seven-headed nāga who tried to
protect them from an invasion by the Siamese army in 1827.
</item 35>

<item 36>
Thới Bình District
Thới Bình is a rural district of Cà Mau Province in the Mekong Delta region of Vietnam. As of 2003 the district had a population of 138,763. The district covers
an area of 631 km². The district capital lies at Thới Bình. Thới Bình borders U Minh District to the west, Kiên Giang Province to the north, Bạc Liêu Province
to the east and northeast, and Cà Mau to the south.
</item 36>

<item 37>
Ban Pha Tang
Ban Pha Tang or Ban Phatang is a small town in Vientiane Province, Laos. It is located north along Route 13 from Vang Vieng, north of Ban Pakpo, on the bank of
the Nam Song River. From Ban Pha Tang, the road climbs steeply to Ban Phahom, Ban Thieng and Muang Kasi. Lonely Planet describes it as a "pretty riverside
village named after Pha Tang, a towering limestone cliff. The town's bridge offers a very photogenic view of its namesake." Phatang Resort lies to the south of
the settlement.
</item 37>

<item 38>
Mueang Phan
Mueang Phan () is a village and "tambon" (subdistrict) of Phan District, in Chiang Rai Province, Thailand. In 2005 it had a total population of 19,326 people.
The "tambon" contains 25 villages.
</item 38>

<item 39>
A Lưới District
A Lưới is a rural district of Thừa Thiên-Huế Province in the North Central Coast region of Vietnam. It is located west in the highly mountainous area of A Shau
Valley bordering Laos. The population includes many Bru, Hoa and Tà Ôi people. As of 2003 the district had a population of 38,616. The district covers an area
of 1,229 km² and its capital lies at A Lưới, a former French airfield, later used by the Americans in Operation Delaware and then by the North Vietnamese for
courier flights.
</item 39>

<item 40>
Ho Chi Minh trail
Hồ Chí Minh Trail Southeastern Laos Ho Chi Minh Trail, 1967 Type Logistical system Site information Controlled by National Liberation Front Site history Built
1959 -- 1975 In use 1959 -- 1975 Battles / wars Operation Barrel Roll Operation Steel Tiger Operation Tiger Hound Operation Commando Hunt Cambodian Incursion
Operation Lam Son 719 Ho Chi Minh Campaign Operation Left Jab Operation Honorable Dragon Operation Diamond Arrow Project Copper Operation Phiboonpol Operation
Sayasila Operation Bedrock Operation Thao La Operation Black Lion Garrison information Past commanders Võ Bẩm Phan Trọng Tuệ Đồng Sỹ Nguyên Hoàng Thế Thiện
Garrison 5,000 -- 60,000
</item 40>

<item 41>
Nam Theun
Nam Theun, also known as Khading, is a river in Laos, in Khammouane and Bolikhamsai Provinces. Together with its tributaries Nam One, Nam Noy, and Nam Theun it
has total length of and drains an area of . "Nam Theun" is also three options for large dams on the same river, called Nam Theun 1, Nam Theun 1-2 and Nam Theun
2. Nam Theun 2, which was considered the most economic of the three options, is in operation.
</item 41>

<item 42>
Lam Takhong Dam
The Lam Takhong Dam (; ) is an embankment dam on the Lam Takhong River between Pak Chong District and Sikhio District in Nakhon Ratchasima Province, Thailand.
The dam was originally constructed in 1974 for the purposes of irrigation and water supply but after 2002, its water storage also serves as the lower reservoir
for the Lam Takhong pumped storage power plant, Thailand's first power plant of that type.
</item 42>

<item 43>
Pak Tam Chung
Pak Tam Chung () is an area in the southern part of the Sai Kung Peninsula in the New Territories of Hong Kong. It is administratively under the Sai Kung
District.
</item 43>

<item 44>
Zone 5 Military Museum, Danang
The Zone 5 Military Museum (Bao Tang Khu 5) is a military museum located at 3 Duy Tân, Da Nang, Vietnam. It covers all Vietnamese resistance to foreign
occupation from the Chinese occupation, the First Indochina War with the French, the Vietnam War and the current standoff with China over the Spratly Islands
and the Paracel Islands.
</item 44>

<item 45>
Lâm Đồng Province
Lâm Đồng () is a province located in the Central Highlands () region of Vietnam. Its capital is Da Lat. Lâm Đồng borders Khánh Hòa Province and Ninh Thuận
Province to the east, Đồng Nai Province to the southwest, Bình Thuận Province to the southeast, Đắk Lắk Province to the north, and Đắk Nông Province to the
northwest. It is the only Central Highlands province which does not share its western border with Cambodia.
</item 45>

<item 46>
Vat Yotkeo
Vat Yotkeo was a temple in Laos which was built between during the rule of King Sai Setthathirat. It was destroyed in 1828 by the Thais, who burned and pillaged
Vientiane following the defeat of the last king of the Vientiane dynasty of Lan Xang, Chao Anouvong.
</item 46>

<item 47>
A Lim
A Lim is a village in south-eastern Laos near the border with Vietnam. It is located in Kaleum District in Sekong Province.
</item 47>

<item 48>
Na Khaulom
Na Khaulom or Ban Na Khaulom is a village in Bolikhamsai Province, in western Laos. It lies in Paksan District, to the east by road from Nong Boua and Paksan
near the border with Thailand.Na Khaulom is the eastern point of the road leading out of Paksan. At Na Khaulom the road splits north-south. The small town of
Borikham lies to the north.
</item 48>

<item 49>
Lung Leng
Lung Leng is an archaeological site located in Sa Binh commune, Sa Thầy District, Kon Tum Province of the Central Highlands region of Vietnam.
</item 49>

<item 50>
Ban Pae
Ban Pae () is a "tambon" (sub-district) of Chom Thong District, in Chiang Mai Province, Thailand. In 2005 it had a population of 12,050 people. The "tambon"
contains 18 villages.
</item 50>
=== END ITEM id=95ae36af9e23bd2a ===

=== ITEM id=011d0e3737cb8716 ===
Gold sentences and facts:
Sentence 0: Sylvester is a name derived from the Latin adjective silvestris meaning ``wooded ''or`` wild'', which derives from the noun silva meaning ``woodland ''. Classical Latin spells this with i. In Classical Latin y represented a separate sound distinct from i, not a native Latin sound but one used in transcriptions of foreign words. After the Classical period y came to be pronounced as i. Spellings with Sylv - in place of Silv - date from after the Classical period.
  Fact 0.0: Sylvester is a name derived from the Latin adjective silvestris meaning "wooded" or "wild".
  Fact 0.1: The Latin adjective silvestris derives from the noun silva meaning "woodland".
  Fact 0.2: Classical Latin spells this name with i.
  Fact 0.3: In Classical Latin, y represented a separate sound distinct from i.
  Fact 0.4: The y sound was not a native Latin sound but was used in transcriptions of foreign words.
  Fact 0.5: After the Classical period, y came to be pronounced as i.
  Fact 0.6: Spellings with Sylv- in place of Silv- date from after the Classical period.
Sentence 1: Charlemagne's court in Aachen was the centre of the cultural revival sometimes referred to as the "Carolingian Renaissance". Literacy increased, as did development in the arts, architecture and jurisprudence, as well as liturgical and scriptural studies. The English monk Alcuin (d. 804) was invited to Aachen and brought the education available in the monasteries of Northumbria. Charlemagne's chancery—or writing office—made use of a new script today known as Carolingian minuscule,[M] allowing a common writing style that advanced communication across much of Europe. Charlemagne sponsored changes in church liturgy, imposing the Roman form of church service on his domains, as well as the Gregorian chant in liturgical music for the churches. An important activity for scholars during this period was the copying, correcting, and dissemination of basic works on religious and secular topics, with the aim of encouraging learning. New works on religious topics and schoolbooks were also produced. Grammarians of the period modified the Latin language, changing it from the Classical Latin of the Roman Empire into a more flexible form to fit the needs of the church and government. By the reign of Charlemagne, the language had so diverged from the classical that it was later called Medieval Latin.
  Fact 1.0: Charlemagne's court in Aachen was the centre of the cultural revival sometimes referred to as the "Carolingian Renaissance".
  Fact 1.1: Literacy increased during the Carolingian Renaissance.
  Fact 1.2: Development in the arts increased during the Carolingian Renaissance.
  Fact 1.3: Development in architecture increased during the Carolingian Renaissance.
  Fact 1.4: Development in jurisprudence increased during the Carolingian Renaissance.
  Fact 1.5: Liturgical studies developed during the Carolingian Renaissance.
  Fact 1.6: Scriptural studies developed during the Carolingian Renaissance.
  Fact 1.7: The English monk Alcuin (d. 804) was invited to Aachen.
  Fact 1.8: Alcuin brought the education available in the monasteries of Northumbria to Aachen.
  Fact 1.9: Charlemagne's chancery made use of a new script today known as Carolingian minuscule.
  Fact 1.10: Carolingian minuscule allowed a common writing style that advanced communication across much of Europe.
  Fact 1.11: Charlemagne sponsored changes in church liturgy.
  Fact 1.12: Charlemagne imposed the Roman form of church service on his domains.
  Fact 1.13: Charlemagne sponsored the use of the Gregorian chant in liturgical music for the churches.
  Fact 1.14: An important activity for scholars during this period was the copying, correcting, and dissemination of basic works on religious and secular topics.
  Fact 1.15: The copying and dissemination of basic works was done with the aim of encouraging learning.
  Fact 1.16: New works on religious topics were produced.
  Fact 1.17: New schoolbooks were produced.
  Fact 1.18: Grammarians of the period modified the Latin language from the Classical Latin of the Roman Empire into a more flexible form.
  Fact 1.19: The modified Latin was made to fit the needs of the church and government.
  Fact 1.20: By the reign of Charlemagne, the language had so diverged from the classical that it was later called Medieval Latin.
Sentence 2: In 768 Pepin's son Charlemagne became King of the Franks and began an extensive expansion of the realm. He eventually incorporated the territories of present - day France, Germany, northern Italy, and beyond, linking the Frankish kingdom with Papal lands. On Christmas Day of 800, Pope Leo III crowned Charlemagne emperor, restoring the title in the West for the first time in over three centuries.
  Fact 2.0: In 768, Pepin's son Charlemagne became King of the Franks.
  Fact 2.1: Charlemagne began an extensive expansion of the realm.
  Fact 2.2: The realm eventually incorporated the territories of present-day France, Germany, northern Italy, and beyond.
  Fact 2.3: Charlemagne linked the Frankish kingdom with Papal lands.
  Fact 2.4: On Christmas Day of 800, Pope Leo III crowned Charlemagne emperor.
  Fact 2.5: The coronation restored the title of emperor in the West for the first time in over three centuries.

Retrieved items:
<item 1>
Slavs
The word slovo ("word") and the related slava ("fame") and slukh ("hearing") originate from the Proto-Indo-European root *ḱlew- ("be spoken of, fame"), cognate
with Ancient Greek κλῆς (klês - "famous"), whence the name Pericles, and Latin clueo ("be called"), and English loud.
</item 1>

<item 2>
Middle Ages
The coronation of Charlemagne as emperor on Christmas Day 800 is regarded as a turning point in medieval history, marking a return of the Western Roman Empire,
since the new emperor ruled over much of the area previously controlled by the western emperors. It also marks a change in Charlemagne's relationship with the
Byzantine Empire, as the assumption of the imperial title by the Carolingians asserted their equivalence to the Byzantine state. There were several differences
between the newly established Carolingian Empire and both the older Western Roman Empire and the concurrent Byzantine Empire. The Frankish lands were rural in
character, with only a few small cities. Most of the people were peasants settled on small farms. Little trade existed and much of that was with the British
Isles and Scandinavia, in contrast to the older Roman Empire with its trading networks centred on the Mediterranean. The empire was administered by an itinerant
court that travelled with the emperor, as well as approximately 300 imperial officials called counts, who administered the counties the empire had been divided
into. Clergy and local bishops served as officials, as well as the imperial officials called missi dominici, who served as roving inspectors and
troubleshooters.
</item 2>

<item 3>
History of Germany
The concept of Germany as a distinct region in central Europe can be traced to Roman commander Julius Caesar, who referred to the unconquered area east of the
Rhine as Germania, thus distinguishing it from Gaul (France), which he had conquered. The victory of the Germanic tribes in the Battle of the Teutoburg Forest
(AD 9) prevented annexation by the Roman Empire, although the Roman provinces of Germania Superior and Germania Inferior were established along the Rhine.
Following the Fall of the Western Roman Empire, the Franks conquered the other West Germanic tribes. When the Frankish Empire was divided among Charlemagne's
heirs in 843, the eastern part became East Francia. In 962, Otto I became the first emperor of the Holy Roman Empire, the medieval German state.
</item 3>

<item 4>
Middle Ages
Chivalry and the ethos of courtly love developed in royal and noble courts. This culture was expressed in the vernacular languages rather than Latin, and
comprised poems, stories, legends, and popular songs spread by troubadours, or wandering minstrels. Often the stories were written down in the chansons de
geste, or "songs of great deeds", such as The Song of Roland or The Song of Hildebrand. Secular and religious histories were also produced. Geoffrey of Monmouth
(d. c. 1155) composed his Historia Regum Britanniae, a collection of stories and legends about Arthur. Other works were more clearly history, such as Otto von
Freising's (d. 1158) Gesta Friderici Imperatoris detailing the deeds of Emperor Frederick Barbarossa, or William of Malmesbury's (d. c. 1143) Gesta Regum on the
kings of England.
</item 4>

<item 5>
Middle Ages
By the reign of Charlemagne, the language had so diverged from the classical that it was later called Medieval Latin.
</item 5>

<item 6>
Normans
The Normans (Norman: Nourmands; French: Normands; Latin: Normanni) were the people who in the 10th and 11th centuries gave their name to Normandy, a region in
France. They were descended from Norse ("Norman" comes from "Norseman") raiders and pirates from Denmark, Iceland and Norway who, under their leader Rollo,
agreed to swear fealty to King Charles III of West Francia. Through generations of assimilation and mixing with the native Frankish and Roman-Gaulish
populations, their descendants would gradually merge with the Carolingian-based cultures of West Francia. The distinct cultural and ethnic identity of the
Normans emerged initially in the first half of the 10th century, and it continued to evolve over the succeeding centuries.
</item 6>

<item 7>
Sylvester
Sylvester is a name derived from the Latin adjective silvestris meaning ``wooded ''or`` wild'', which derives from the noun silva meaning ``woodland ''.
Classical Latin spells this with i. In Classical Latin y represented a separate sound distinct from i, not a native Latin sound but one used in transcriptions
of foreign words. After the Classical period y came to be pronounced as i. Spellings with Sylv - in place of Silv - date from after the Classical period.
</item 7>

<item 8>
Czech language
Around the sixth century AD, a tribe of Slavs arrived in a portion of Central Europe. According to legend they were led by a hero named Čech, from whom the word
"Czech" derives. The ninth century brought the state of Great Moravia, whose first ruler (Rastislav of Moravia) invited Byzantine ruler Michael III to send
missionaries in an attempt to reduce the influence of East Francia on religious and political life in his country. These missionaries, Constantine and
Methodius, helped to convert the Czechs from traditional Slavic paganism to Christianity and established a church system. They also brought the Glagolitic
alphabet to the West Slavs, whose language was previously unwritten. This language, later known as Proto-Czech, was beginning to separate from its fellow West
Slavic hatchlings Proto-Slovak, Proto-Polish and Proto-Sorbian. Among other features, Proto-Czech was marked by its ephemeral use of the voiced velar fricative
consonant (/ɣ/) and consistent stress on the first syllable.
</item 8>

<item 9>
Charlemagne
Charlemagne (/ ˈʃɑːrləmeɪn /) or Charles the Great (2 April 742 -- 28 January 814), numbered Charles I, was King of the Franks from 768, King of the Lombards
from 774 and Holy Roman Emperor from 800. He united much of Europe during the early Middle Ages. He was the first recognised emperor in western Europe since the
fall of the Western Roman Empire three centuries earlier. The expanded Frankish state that Charlemagne founded is called the Carolingian Empire.
</item 9>

<item 10>
Switzerland
In the Early Middle Ages, from the end of the 4th century, the western extent of modern-day Switzerland was part of the territory of the Kings of the
Burgundians. The Alemanni settled the Swiss plateau in the 5th century and the valleys of the Alps in the 8th century, forming Alemannia. Modern-day Switzerland
was therefore then divided between the kingdoms of Alemannia and Burgundy. The entire region became part of the expanding Frankish Empire in the 6th century,
following Clovis I's victory over the Alemanni at Tolbiac in 504 AD, and later Frankish domination of the Burgundians.
</item 10>

<item 11>
Holy Roman Empire
In 768 Pepin's son Charlemagne became King of the Franks and began an extensive expansion of the realm. He eventually incorporated the territories of present -
day France, Germany, northern Italy, and beyond, linking the Frankish kingdom with Papal lands. On Christmas Day of 800, Pope Leo III crowned Charlemagne
emperor, restoring the title in the West for the first time in over three centuries.
</item 11>

<item 12>
Gallia Belgica
Provincia Belgica Province of the Roman Empire 22 BC -- 5th century Capital Durocortorum (modern Reims) Augusta Treverorum (modern Trier) Historical era
Antiquity Established after the Gallic Wars 22 BC Ended with Frankish Kingdoms 5th century Today part of Belgium France Luxembourg Germany < 90 Netherlands < 90
</item 12>

<item 13>
Normans
The Norman dynasty had a major political, cultural and military impact on medieval Europe and even the Near East. The Normans were famed for their martial
spirit and eventually for their Christian piety, becoming exponents of the Catholic orthodoxy into which they assimilated. They adopted the Gallo-Romance
language of the Frankish land they settled, their dialect becoming known as Norman, Normaund or Norman French, an important literary language. The Duchy of
Normandy, which they formed by treaty with the French crown, was a great fief of medieval France, and under Richard I of Normandy was forged into a cohesive and
formidable principality in feudal tenure. The Normans are noted both for their culture, such as their unique Romanesque architecture and musical traditions, and
for their significant military accomplishments and innovations. Norman adventurers founded the Kingdom of Sicily under Roger II after conquering southern Italy
on the Saracens and Byzantines, and an expedition on behalf of their duke, William the Conqueror, led to the Norman conquest of England at the Battle of
Hastings in 1066.
</item 13>

<item 14>
Holy Roman Emperor
Emperor of the Holy Roman Empire Romanorum Imperator Imperial Double - headed Reichsadler used by the Habsburg emperors of the early modern period Last in
Office Francis II 5 July 1792 -- 6 August 1806 Details Style His Imperial Majesty First monarch Charlemagne Last monarch Francis II Formation 25 December 800
Abolition 6 August 1806 Appointer see Coronation of the Holy Roman Emperor
</item 14>

<item 15>
Middle Ages
Charlemagne's court in Aachen was the centre of the cultural revival sometimes referred to as the "Carolingian Renaissance". Literacy increased, as did
development in the arts, architecture and jurisprudence, as well as liturgical and scriptural studies. The English monk Alcuin (d. 804) was invited to Aachen
and brought the education available in the monasteries of Northumbria. Charlemagne's chancery—or writing office—made use of a new script today known as
Carolingian minuscule,[M] allowing a common writing style that advanced communication across much of Europe. Charlemagne sponsored changes in church liturgy,
imposing the Roman form of church service on his domains, as well as the Gregorian chant in liturgical music for the churches. An important activity for
scholars during this period was the copying, correcting, and dissemination of basic works on religious and secular topics, with the aim of encouraging learning.
New works on religious topics and schoolbooks were also produced. Grammarians of the period modified the Latin language, changing it from the Classical Latin of
the Roman Empire into a more flexible form to fit the needs of the church and government.
</item 15>

<item 16>
Middle Ages
The ecclesiastical structure of the Roman Empire survived the movements and invasions in the west mostly intact, but the papacy was little regarded, and few of
the western bishops looked to the bishop of Rome for religious or political leadership. Many of the popes prior to 750 were more concerned with Byzantine
affairs and eastern theological controversies. The register, or archived copies of the letters, of Pope Gregory the Great (pope 590–604) survived, and of those
more than 850 letters, the vast majority were concerned with affairs in Italy or Constantinople. The only part of Western Europe where the papacy had influence
was Britain, where Gregory had sent the Gregorian mission in 597 to convert the Anglo-Saxons to Christianity. Irish missionaries were most active in Western
Europe between the 5th and the 7th centuries, going first to England and Scotland and then on to the continent. Under such monks as Columba (d. 597) and
Columbanus (d. 615), they founded monasteries, taught in Latin and Greek, and authored secular and religious works.
</item 16>

<item 17>
Germans
By the Middle Ages, large numbers of Jews lived in the Holy Roman Empire and had assimilated into German culture, including many Jews who had previously
assimilated into French culture and had spoken a mixed Judeo-French language. Upon assimilating into German culture, the Jewish German peoples incorporated
major parts of the German language and elements of other European languages into a mixed language known as Yiddish. However tolerance and assimilation of Jews
in German society suddenly ended during the Crusades with many Jews being forcefully expelled from Germany and Western Yiddish disappeared as a language in
Germany over the centuries, with German Jewish people fully adopting the German language.
</item 17>

<item 18>
Toul
In 612, King Theudebert II of Austrasia was defeated by King Theuderic II of Burgundy near Toul. By the Treaty of Meerssen of 870, Toul became part of East
Francia, the later Holy Roman Empire. During the High Middle Ages, it became a Free Imperial City. Toul was annexed to France by King Henry II in 1552; this was
recognized by the Holy Roman Empire in the Peace of Westphalia of 1648. It then was a part of the French province of the Three Bishoprics.
</item 18>

<item 19>
Middle Ages
Depopulation, deurbanisation, invasion, and movement of peoples, which had begun in Late Antiquity, continued in the Early Middle Ages. The barbarian invaders,
including various Germanic peoples, formed new kingdoms in what remained of the Western Roman Empire. In the 7th century, North Africa and the Middle East—once
part of the Eastern Roman Empire—came under the rule of the Caliphate, an Islamic empire, after conquest by Muhammad's successors. Although there were
substantial changes in society and political structures, the break with Antiquity was not complete. The still-sizeable Byzantine Empire survived in the east and
remained a major power. The empire's law code, the Code of Justinian, was rediscovered in Northern Italy in 1070 and became widely admired later in the Middle
Ages. In the West, most kingdoms incorporated the few extant Roman institutions. Monasteries were founded as campaigns to Christianise pagan Europe continued.
The Franks, under the Carolingian dynasty, briefly established the Carolingian Empire during the later 8th and early 9th century.
</item 19>

<item 20>
Charlemagne
Charlemagne (/ ˈʃɑːrləmeɪn /) or Charles the Great (2 April 742 -- 28 January 814), numbered Charles I, was King of the Franks from 768, King of the Lombards
from 774, and Holy Roman Emperor from 800. He united much of western and central Europe during the early Middle Ages. He was the first recognized emperor to
rule from western Europe since the fall of the Western Roman Empire three centuries earlier. The expanded Frankish state that Charlemagne founded is called the
Carolingian Empire. He was later invalidly canonized by the antipope Paschal III.
</item 20>
=== END ITEM id=011d0e3737cb8716 ===

=== ITEM id=d9b32f059926ca11 ===
Gold sentences and facts:
Sentence 0: The discovery of new maritime trade routes by Western European states allowed them to avoid the Ottoman trade monopoly. The Portuguese discovery of the Cape of Good Hope in 1488 initiated a series of Ottoman-Portuguese naval wars in the Indian Ocean throughout the 16th century. The Somali Muslim Ajuran Empire, allied with the Ottomans, defied the Portuguese economic monopoly in the Indian Ocean by employing a new coinage which followed the Ottoman pattern, thus proclaiming an attitude of economic independence in regard to the Portuguese.
  Fact 0.0: The discovery of new maritime trade routes by Western European states allowed them to avoid the Ottoman trade monopoly.
  Fact 0.1: The Portuguese discovered the Cape of Good Hope in 1488.
  Fact 0.2: The Portuguese discovery of the Cape of Good Hope initiated a series of Ottoman-Portuguese naval wars in the Indian Ocean throughout the 16th century.
  Fact 0.3: The Somali Muslim Ajuran Empire was allied with the Ottomans.
  Fact 0.4: The Ajuran Empire defied the Portuguese economic monopoly in the Indian Ocean by employing a new coinage.
  Fact 0.5: The Ajuran Empire's new coinage followed the Ottoman pattern.
  Fact 0.6: The Ajuran Empire's new coinage proclaimed an attitude of economic independence in regard to the Portuguese.
Sentence 1: Ban Kenpha is a village in Houaphanh Province, northeastern Laos. It is to the northeast of Vieng Kham, not far from Muang Xon.
  Fact 1.0: Ban Kenpha is a village in Houaphanh Province, northeastern Laos.
  Fact 1.1: Ban Kenpha is northeast of Vieng Kham.
  Fact 1.2: Ban Kenpha is not far from Muang Xon.
Sentence 2: The dynasty regrouped and defeated the Portuguese in 1613 and Siam in 1614. It restored a smaller, more manageable kingdom, encompassing Lower Myanmar, Upper Myanmar, Shan states, Lan Na and upper Tenasserim. The Restored Toungoo kings created a legal and political framework whose basic features would continue well into the 19th century. The crown completely replaced the hereditary chieftainships with appointed governorships in the entire Irrawaddy valley, and greatly reduced the hereditary rights of Shan chiefs. Its trade and secular administrative reforms built a prosperous economy for more than 80 years. From the 1720s onward, the kingdom was beset with repeated Meithei raids into Upper Myanmar and a nagging rebellion in Lan Na. In 1740, the Mon of Lower Myanmar founded the Restored Hanthawaddy Kingdom. Hanthawaddy forces sacked Ava in 1752, ending the 266-year-old Toungoo Dynasty.
  Fact 2.0: The Toungoo dynasty regrouped and defeated the Portuguese in 1613.
  Fact 2.1: The Toungoo dynasty defeated Siam in 1614.
  Fact 2.2: The Toungoo dynasty restored a smaller, more manageable kingdom, encompassing Lower Myanmar, Upper Myanmar, Shan states, Lan Na and upper Tenasserim.
  Fact 2.3: The Restored Toungoo kings created a legal and political framework whose basic features would continue well into the 19th century.
  Fact 2.4: The crown completely replaced the hereditary chieftainships with appointed governorships in the entire Irrawaddy valley.
  Fact 2.5: The crown greatly reduced the hereditary rights of Shan chiefs.
  Fact 2.6: The Toungoo dynasty's trade and secular administrative reforms built a prosperous economy for more than 80 years.
  Fact 2.7: From the 1720s onward, the Toungoo kingdom was beset with repeated Meithei raids into Upper Myanmar.
  Fact 2.8: From the 1720s onward, the Toungoo kingdom faced a nagging rebellion in Lan Na.
  Fact 2.9: In 1740, the Mon of Lower Myanmar founded the Restored Hanthawaddy Kingdom.
  Fact 2.10: Hanthawaddy forces sacked Ava in 1752.
  Fact 2.11: The sack of Ava in 1752 ended the 266-year-old Toungoo Dynasty.
Sentence 3: Myanmar (also known as Burma) is the northwestern-most country of mainland Southeast Asia, bordering China, India, Bangladesh, Thailand and Laos. It lies along the Indian and Eurasian Plates, to the southeast of the Himalayas. To its west is the Bay of Bengal and to its south is the Andaman Sea. It is strategically located near major Indian Ocean shipping lanes.
  Fact 3.0: Myanmar (also known as Burma) is the northwestern-most country of mainland Southeast Asia.
  Fact 3.1: Myanmar borders China, India, Bangladesh, Thailand and Laos.
  Fact 3.2: Myanmar lies along the Indian and Eurasian Plates.
  Fact 3.3: Myanmar lies to the southeast of the Himalayas.
  Fact 3.4: The Bay of Bengal is to the west of Myanmar.
  Fact 3.5: The Andaman Sea is to the south of Myanmar.
  Fact 3.6: Myanmar is strategically located near major Indian Ocean shipping lanes.

Retrieved items:
<item 1>
Ottoman Empire
The discovery of new maritime trade routes by Western European states allowed them to avoid the Ottoman trade monopoly. The Portuguese discovery of the Cape of
Good Hope in 1488 initiated a series of Ottoman-Portuguese naval wars in the Indian Ocean throughout the 16th century. The Somali Muslim Ajuran Empire, allied
with the Ottomans, defied the Portuguese economic monopoly in the Indian Ocean by employing a new coinage which followed the Ottoman pattern, thus proclaiming
an attitude of economic independence in regard to the Portuguese.
</item 1>

<item 2>
Djibouti
Djibouti ( (listen) jih-BOO-tee; Afar: Yibuuti, Arabic: جيبوتي‎ Jībūtī, French: Djibouti, Somali: Jabuuti, officially the Republic of Djibouti) is a country
located in the Horn of Africa. It is bordered by Eritrea in the north, Ethiopia in the west and south, and Somalia in the southeast. The remainder of the border
is formed by the Red Sea and the Gulf of Aden at the east. Djibouti occupies a total area of 23,200 km2 (8,958 sq mi). The state of Djibouti is predominantly
inhabited by two ethnic groups, the Somali and the Afar people, the Somalis being the major ethnic group of the country.
</item 2>

<item 3>
Ogaden War
As Somalia gained military strength, Ethiopia grew weaker. In September 1974, Emperor Haile Selassie had been overthrown by the Derg (the military council),
marking a period of turmoil. The Derg quickly fell into internal conflict to determine who would have primacy. Meanwhile, various anti-Derg as well as
separatist movements began throughout the country. The regional balance of power now favoured Somalia.
</item 3>

<item 4>
Somalis
The Somali flag is an ethnic flag conceived to represent ethnic Somalis. It was created in 1954 by the Somali scholar Mohammed Awale Liban, after he had been
selected by the labour trade union of the Trust Territory of Somalia to come up with a design. Upon independence in 1960, the flag was adopted as the national
flag of the nascent Somali Republic. The five-pointed Star of Unity in the flag's center represents the Somali ethnic group inhabiting the five territories in
Greater Somalia.
</item 4>

<item 5>
Somalis
The birth of Islam on the opposite side of Somalia's Red Sea coast meant that Somali merchants, sailors and expatriates living in the Arabian Peninsula
gradually came under the influence of the new religion through their converted Arab Muslim trading partners. With the migration of fleeing Muslim families from
the Islamic world to Somalia in the early centuries of Islam and the peaceful conversion of the Somali population by Somali Muslim scholars in the following
centuries, the ancient city-states eventually transformed into Islamic Mogadishu, Berbera, Zeila, Barawa and Merca, which were part of the Berberi civilization.
The city of Mogadishu came to be known as the City of Islam, and controlled the East African gold trade for several centuries.
</item 5>

<item 6>
Somalis
Somali people in the Horn of Africa are divided among different countries (Somalia, Djibouti, Ethiopia, and northeastern Kenya) that were artificially and some
might say arbitrarily partitioned by the former imperial powers. Pan-Somalism is an ideology that advocates the unification of all ethnic Somalis once part of
Somali empires such as the Ajuran Empire, the Adal Sultanate, the Gobroon Dynasty and the Dervish State under one flag and one nation. The Siad Barre regime
actively promoted Pan-Somalism, which eventually led to the Ogaden War between Somalia on one side, and Ethiopia, Cuba and the Soviet Union on the other.
</item 6>

<item 7>
Somalis
Following World War II, Britain retained control of both British Somaliland and Italian Somaliland as protectorates. In 1945, during the Potsdam Conference, the
United Nations granted Italy trusteeship of Italian Somaliland, but only under close supervision and on the condition — first proposed by the Somali Youth
League (SYL) and other nascent Somali political organizations, such as Hizbia Digil Mirifle Somali (HDMS) and the Somali National League (SNL) — that Somalia
achieve independence within ten years. British Somaliland remained a protectorate of Britain until 1960.
</item 7>

<item 8>
Somalis
Somali dialects are divided into three main groups: Northern, Benaadir and Maay. Northern Somali (or Northern-Central Somali) forms the basis for Standard
Somali. Benaadir (also known as Coastal Somali) is spoken on the Benadir coast from Adale to south of Merca, including Mogadishu, as well as in the immediate
hinterland. The coastal dialects have additional phonemes which do not exist in Standard Somali. Maay is principally spoken by the Digil and Mirifle (Rahanweyn)
clans in the southern areas of Somalia.
</item 8>

<item 9>
Somalis
Somalis (Somali: Soomaali, Arabic: صومال‎) are an ethnic group inhabiting the Horn of Africa (Somali Peninsula). The overwhelming majority of Somalis speak the
Somali language, which is part of the Cushitic branch of the Afro-Asiatic family. They are predominantly Sunni Muslim. Ethnic Somalis number around 16-20
million and are principally concentrated in Somalia (around 12.3 million), Ethiopia (4.6 million), Kenya (2.4 million), and Djibouti (464,600), with many also
residing in parts of the Middle East, North America and Europe.
</item 9>

<item 10>
Somalis
A referendum was held in neighboring Djibouti (then known as French Somaliland) in 1958, on the eve of Somalia's independence in 1960, to decide whether or not
to join the Somali Republic or to remain with France. The referendum turned out in favour of a continued association with France, largely due to a combined yes
vote by the sizable Afar ethnic group and resident Europeans. There was also widespread vote rigging, with the French expelling thousands of Somalis before the
referendum reached the polls. The majority of those who voted no were Somalis who were strongly in favour of joining a united Somalia, as had been proposed by
Mahmoud Harbi, Vice President of the Government Council. Harbi was killed in a plane crash two years later. Djibouti finally gained its independence from France
in 1977, and Hassan Gouled Aptidon, a Somali who had campaigned for a yes vote in the referendum of 1958, eventually wound up as Djibouti's first president
(1977–1991).
</item 10>
=== END ITEM id=d9b32f059926ca11 ===

=== ITEM id=ceb9c3db927d5547 ===
Gold sentences and facts:
Sentence 0: The Dukes of Hazzard follows the adventures of ``The Duke Boys, ''cousins Bo Duke (John Schneider) and Luke Duke (Tom Wopat) (including Coy and Vance Duke for most of season 5), who live on a family farm in fictional Hazzard County, Georgia, with their attractive female cousin Daisy (Catherine Bach) and their wise old Uncle Jesse (Denver Pyle). The Duke boys race around in their customized 1969 Dodge Charger stock car, dubbed (The) General Lee, evading crooked and corrupt county commissioner Boss Hogg (Sorrell Booke) and his bumbling and corrupt Sheriff Rosco P. Coltrane (James Best) along with his deputy (s), and always managing to get caught in the middle of the various escapades and incidents that often occur in the area. Bo and Luke had previously been sentenced to probation for illegal transportation of moonshine; their Uncle Jesse made a plea bargain with the U.S. Government to refrain from distilling moonshine in exchange for Bo and Luke's freedom. As a result, Bo and Luke are on probation and not allowed to carry firearms -- instead, they often use compound bows, sometimes with arrows tipped with dynamite -- or to leave Hazzard County unless they get probation permission from their probation officer, Boss Hogg, although the exact details of their probation terms vary from episode to episode. Sometimes it is implied that they would be jailed for merely crossing the county line; on other occasions, it is shown that they may leave Hazzard, as long as they are back within a certain time limit. Several other technicalities of their probation also came into play at various times.
  Fact 0.0: The Dukes of Hazzard follows the adventures of the Duke Boys.
  Fact 0.1: Bo Duke is a cousin of Luke Duke.
  Fact 0.2: Bo Duke is played by John Schneider.
  Fact 0.3: Luke Duke is played by Tom Wopat.
  Fact 0.4: Coy and Vance Duke are cousins who appear for most of season 5.
  Fact 0.5: Bo Duke and Luke Duke live on a family farm in fictional Hazzard County, Georgia.
  Fact 0.6: Daisy Duke is their attractive female cousin.
  Fact 0.7: Daisy Duke is played by Catherine Bach.
  Fact 0.8: Uncle Jesse is their wise old uncle.
  Fact 0.9: Uncle Jesse is played by Denver Pyle.
  Fact 0.10: The Duke boys race around in a customized 1969 Dodge Charger stock car called The General Lee.
  Fact 0.11: Boss Hogg is a crooked and corrupt county commissioner played by Sorrell Booke.
  Fact 0.12: Sheriff Rosco P. Coltrane is a bumbling and corrupt sheriff played by James Best.
  Fact 0.13: Sheriff Rosco P. Coltrane works with his deputy or deputies.
  Fact 0.14: The Duke boys evade Boss Hogg and Sheriff Rosco P. Coltrane.
  Fact 0.15: The Duke boys often get caught in the middle of various escapades and incidents that occur in the area.
Sentence 1: State of Georgia Flag Seal Nickname (s): Peach State, Empire State of the South Motto (s): Wisdom, Justice, Moderation State song (s): ``Georgia on My Mind ''Official language English Spoken languages English, Spanish (7.42%) Demonym Georgian Capital (and largest city) Atlanta Largest metro Atlanta metropolitan area Area Ranked 24th Total 59,425 sq mi (153,909 km) Width 230 miles (370 km) Length 298 miles (480 km)% water 2.6 Latitude 30.356 -- 34.985 ° N Longitude 80.840 -- 85.605 ° W Population Ranked 8th Total 10,310,371 (2016 est.) Density 165 / sq mi (65.4 / km) Ranked 18th Median household income $50,768 (39th) Elevation Highest point Brasstown Bald 4,784 ft (1,458 m) Mean 600 ft (180 m) Lowest point Atlantic Ocean Sea level Before statehood Province of Georgia Admission to Union January 2, 1788 (4th) Governor Nathan Deal (R) Lieutenant Governor Casey Cagle (R) Legislature Georgia General Assembly Upper house State Senate Lower house House of Representatives U.S. Senators Johnny Isakson (R) David Perdue (R) U.S. House delegation 10 Republicans, 4 Democrats (list) Time zone Eastern: UTC − 5 / − 4 ISO 3166 US - GA Abbreviations GA, Ga. Website www.georgia.gov
  Fact 1.0: Bo and Luke had previously been sentenced to probation for illegal transportation of moonshine.
  Fact 1.1: Their Uncle Jesse made a plea bargain with the U.S. Government.
  Fact 1.2: Under the plea bargain, Uncle Jesse agreed to refrain from distilling moonshine.
  Fact 1.3: In exchange for the plea bargain, Bo and Luke were freed.
  Fact 1.4: Bo and Luke are on probation.
  Fact 1.5: Bo and Luke are not allowed to carry firearms.
  Fact 1.6: Bo and Luke often use compound bows instead of firearms.
  Fact 1.7: Bo and Luke sometimes use arrows tipped with dynamite.
  Fact 1.8: Bo and Luke are not allowed to leave Hazzard County unless they get probation permission from their probation officer.
  Fact 1.9: Boss Hogg is their probation officer.
  Fact 1.10: The exact details of their probation terms vary from episode to episode.
  Fact 1.11: Sometimes it is implied that Bo and Luke would be jailed for merely crossing the county line.
  Fact 1.12: On other occasions, it is shown that Bo and Luke may leave Hazzard as long as they are back within a certain time limit.
  Fact 1.13: Several other technicalities of their probation also came into play at various times.

Retrieved items:
<item 1>
The Dukes of Hazzard
The Dukes of Hazzard Genre Action / Adventure Family Comedy - drama Created by Gy Waldron and Jerry Rushing Starring Tom Wopat John Schneider Catherine Bach
Denver Pyle Rick Hurst Sonny Shroyer Ben Jones James Best Sorrell Booke Waylon Jennings Byron Cherry Christopher Mayer Narrated by Waylon Jennings Opening theme
``Good Ol 'Boys ''performed by Waylon Jennings Country of origin United States Original language (s) English No. of seasons 7 No. of episodes 147 (list of
episodes) Production Camera setup Single - camera Running time 45 -- 49 minutes Production company (s) Paul R. Picard Productions and Piggy Productions, Inc.
(season 1) Lou Step Productions (seasons 2 -- 7) Warner Bros. Television Distributor Warner Bros. Television Distribution Release Original network CBS Audio
format Mono Original release January 26, 1979 (1979 - 01 - 26) -- February 8, 1985 (1985 - 02 - 08) Chronology Followed by The Dukes The Dukes of Hazzard:
Reunion!
</item 1>

<item 2>
The Dukes of Hazzard
The Dukes of Hazzard: Hazzard in Hollywood The Dukes of Hazzard (film) The Dukes of Hazzard: The Beginning Related shows Moonrunners (movie) Enos External links
Website www.warnervideo.com/dukesofhazzarddvd/
</item 2>

<item 3>
The Dukes of Hazzard
The Dukes of Hazzard follows the adventures of ``The Duke Boys, ''cousins Bo Duke (John Schneider) and Luke Duke (Tom Wopat) (including Coy and Vance Duke for
most of season 5), who live on a family farm in fictional Hazzard County, Georgia, with their attractive female cousin Daisy (Catherine Bach) and their wise old
Uncle Jesse (Denver Pyle). The Duke boys race around in their customized 1969 Dodge Charger stock car, dubbed (The) General Lee, evading crooked and corrupt
county commissioner Boss Hogg (Sorrell Booke) and his bumbling and corrupt Sheriff Rosco P. Coltrane (James Best) along with his deputy (s), and always managing
to get caught in the middle of the various escapades and incidents that often occur in the area. Bo and Luke had previously been sentenced to probation for
illegal transportation of moonshine; their Uncle Jesse made a plea bargain with the U.S. Government to refrain from distilling moonshine in exchange for Bo and
Luke's freedom.
</item 3>

<item 4>
Georgia (U.S. state)
State of Georgia Flag Seal Nickname (s): Peach State, Empire State of the South Motto (s): Wisdom, Justice, Moderation State song (s): ``Georgia on My Mind
''Official language English Spoken languages English, Spanish (7.42%) Demonym Georgian Capital (and largest city) Atlanta Largest metro Atlanta metropolitan
area Area Ranked 24th Total 59,425 sq mi (153,909 km) Width 230 miles (370 km) Length 298 miles (480 km)% water 2.6 Latitude 30.356 -- 34.985 ° N Longitude
80.840 -- 85.605 ° W Population Ranked 8th Total 10,310,371 (2016 est.)
</item 4>

<item 5>
Georgia (U.S. state)
Density 165 / sq mi (65.4 / km) Ranked 18th Median household income $50,768 (39th) Elevation Highest point Brasstown Bald 4,784 ft (1,458 m) Mean 600 ft (180 m)
Lowest point Atlantic Ocean Sea level Before statehood Province of Georgia Admission to Union January 2, 1788 (4th) Governor Nathan Deal (R) Lieutenant Governor
Casey Cagle (R) Legislature Georgia General Assembly Upper house State Senate Lower house House of Representatives U.S. Senators Johnny Isakson (R) David Perdue
(R) U.S. House delegation 10 Republicans, 4 Democrats (list) Time zone Eastern: UTC − 5 / − 4 ISO 3166 US - GA Abbreviations GA, Ga. Website www.georgia.gov
</item 5>

<item 6>
The Dukes of Hazzard (film)
After retrieving the General Lee before Rosco can, the Dukes go to Atlanta to visit a local university geology lab, meeting up with Katie - Lynn Johnson (Nikki
Griffin), a Hazzard county girl and the Dukes' love interest, and her Australian roommate Annette (Jacqui Maxwell). At the lab, they discover Boss Hogg's
intentions of turning the county into a strip coalmine. They are later arrested by Atlanta Police after running from campus police. Back in Hazzard, Daisy
learns, with the help of Sheriff Deputy Enos Strate (Michael Weston), that Billy Prickett has been hired by Boss Hogg to participate in the Rally as a ringer.
Boss Hogg then heads to Atlanta where he informs the Duke boys, in lock - up, that they are too late to stop him and reveals that the vote on Hogg's proposition
is at the same time as the rally, explaining Billy Prickett's involvement. During a transfer from detainment, Daisy helps the boys escape from the patrol car
and they speed home to try to inform the townsfolk, escaping Atlanta Police, and the Georgia State Patrol after Bo out - maneuvers the city cops.
</item 6>

<item 7>
The Dukes of Hazzard
The Dukes of Hazzard is an American action - comedy television series that aired on CBS from January 26, 1979, to February 8, 1985. The show aired for a total
of 147 episodes spanning seven seasons. The series was inspired by the 1975 film Moonrunners, which was also created by Gy Waldron and had many identical or
similar character names and concepts.
</item 7>

<item 8>
List of municipalities in Georgia (U.S. state)
The largest municipality by population in Georgia is Atlanta with 420,003 residents, and the smallest municipality by population is Edge Hill with 24 residents.
The largest municipality by land area is Augusta, a consolidated city - county, which spans 302.47 sq mi (783.4 km), while Edge Hill and Santa Claus are tied
for the smallest at 0.18 sq mi (0.47 km) each.
</item 8>

<item 9>
The Dukes of Hazzard (film)
Cousins Bo (Seann William Scott), Luke (Johnny Knoxville), and Daisy Duke (Jessica Simpson) run a moonshine business for their Uncle Jesse (Willie Nelson) in
Hazzard County, Georgia. The cousins' primary mode of transportation is an orange 1969 Dodge Charger that the boys affectionately refer to as the ``General Lee
''. Along the way, the family is tormented by corrupt Hazzard County Commissioner Jefferson Davis Hogg, widely known as`` Boss Hogg'' (Burt Reynolds), and his
willing but dimwitted henchman, Sheriff Rosco P. Coltrane (M.C. Gainey).
</item 9>

<item 10>
Luke Duke
Lucas K. ``Luke ''Duke was born on November 6, 1951, Luke is a fictional character in the American television series The Dukes of Hazzard which ran from 1979 to
1985. Luke was played by Tom Wopat.
</item 10>
=== END ITEM id=ceb9c3db927d5547 ===

=== ITEM id=d64250d67761e7f8 ===
Gold sentences and facts:
Sentence 0: Paolo Manalo is a Filipino poet who teaches at the College of Arts and Letters, University of the Philippines. For a time he served as the literary editor of the Philippines Free Press.
  Fact 0.0: Paolo Manalo is a Filipino poet.
  Fact 0.1: Paolo Manalo teaches at the College of Arts and Letters, University of the Philippines.
  Fact 0.2: For a time, Paolo Manalo served as the literary editor of the Philippines Free Press.
Sentence 1: ROTC in the Philippines began in 1912 when the Philippine Constabulary commenced with military instruction at the University of the Philippines. The university's Board of Regents then made representations to the United States Department of War through the Governor - General and received the services of a United States Army officer who took on the duties of a professor of Military Science. Through this arrangement, the first official ROTC unit in the Philippines was established in the University of the Philippines on 3 July 1922.
  Fact 1.0: ROTC in the Philippines began in 1912.
  Fact 1.1: ROTC in the Philippines began when the Philippine Constabulary commenced military instruction at the University of the Philippines.
  Fact 1.2: The University of the Philippines' Board of Regents made representations to the United States Department of War through the Governor-General.
  Fact 1.3: The University of the Philippines' Board of Regents received the services of a United States Army officer through this arrangement.
  Fact 1.4: The United States Army officer took on the duties of a professor of Military Science.
  Fact 1.5: The first official ROTC unit in the Philippines was established in the University of the Philippines.
  Fact 1.6: The first official ROTC unit in the Philippines was established on 3 July 1922.

Retrieved items:
<item 1>
Military history of the United States during World War II
The military history of the United States in World War II covers the war against Germany, Italy, Japan and starting with the 7 December 1941 attack on Pearl
Harbor. During the first two years of World War II, the United States had maintained formal neutrality as made officially in the Quarantine Speech delivered by
U.S. President Franklin D. Roosevelt in 1937, while supplying Britain, the Soviet Union, and China with war material through the Lend - Lease Act which was
signed into law on 11 March 1941, as well as deploying the U.S. military to replace the British invasion forces in Iceland. In the Pacific Theater, there was
unofficial early U.S. combat activity such as the Flying Tigers. The U.S. economic sanctions on Japan, as part of the effort to deter Japanese military
aggression in Asia and the Pacific, was a major cause of the Japanese attack on Pearl Harbor.
</item 1>

<item 2>
Education in the Philippines
In 2011, the Department of Education started to implement the new K - 12 educational system, which also included a new curriculum for all schools nationwide.
The K - 12 program has a so - called ``phased implementation '', which started in S.Y 2011 - 2012.
</item 2>

<item 3>
Alexander Military Law Academy
Alexander Military Law Academy () (1867–1917) was an educational institution in Russian Empire that provided military law education for officers of Russian Army
and Fleet. It was established in 1867 and named after his founder, Emperor Alexander II of Russia in 1908. The Academy was situated in St. Petersburg by 96
Moika Embankment, along with many other institutions of military education.
</item 3>

<item 4>
Helmut Schmidt University
The Helmut Schmidt University (), located in Hamburg, Germany, is a German military educational establishment that was founded in 1973 at the initiative of the
then-Federal Minister of Defence, Helmut Schmidt. Originally known as the "University of the Bundeswehr Hamburg" ("Universität der Bundeswehr"), its complete
official name today is "Helmut-Schmidt-Universität/Universität der Bundeswehr Hamburg". Teaching first started in Autumn of 1973. It is one of two universities
that were established by the Bundeswehr to train and educate its future and existing officers.
</item 4>

<item 5>
Portugal
The Bologna process has been adopted, since 2006, by Portuguese universities and poly-technical institutes. Higher education in state-run educational
establishments is provided on a competitive basis, a system of numerus clausus is enforced through a national database on student admissions. However, every
higher education institution offers also a number of additional vacant places through other extraordinary admission processes for sportsmen, mature applicants
(over 23 years old), international students, foreign students from the Lusosphere, degree owners from other institutions, students from other institutions
(academic transfer), former students (readmission), and course change, which are subject to specific standards and regulations set by each institution or course
department. Most student costs are supported with public money. However, with the increasing tuition fees a student has to pay to attend a Portuguese state-run
higher education institution and the attraction of new types of students (many as part-time students or in evening classes) like employees, businessmen,
parents, and pensioners, many departments make a substantial profit from every additional student enrolled in courses, with benefits for the college or
university's gross tuition revenue and without loss of educational quality (teacher per student, computer per student, classroom size per student, etc.).
</item 5>

<item 6>
Reserve Officers' Training Corps (Philippines)
ROTC in the Philippines began in 1912 when the Philippine Constabulary commenced with military instruction at the University of the Philippines. The
university's Board of Regents then made representations to the United States Department of War through the Governor - General and received the services of a
United States Army officer who took on the duties of a professor of Military Science. Through this arrangement, the first official ROTC unit in the Philippines
was established in the University of the Philippines on 3 July 1922.
</item 6>

<item 7>
Ramón Carrillo
Born in Santiago del Estero, Ramón Carrillo attended the University of Buenos Aires and obtained a degree in Medicine in 1929 with a Gold Medal as best student
in his class.
</item 7>

<item 8>
Portugal
The armed forces have three branches: Navy, Army and Air Force. They serve primarily as a self-defense force whose mission is to protect the territorial
integrity of the country and provide humanitarian assistance and security at home and abroad. As of 2008, the three branches numbered 39,200 active personnel
including 7,500 women. Portuguese military expenditure in 2009 was $5.2 billion, representing 2.1 percent of GDP. Military conscription was abolished in 2004.
The minimum age for voluntary recruitment is 18 years.
</item 8>

<item 9>
La Cantuta massacre
The La Cantuta massacre, in which supposed members of Sendero Luminoso, a university professor and nine students from Lima's La Cantuta University were abducted
by a military death squad, took place in Peru on 18 July 1992 during the presidency of Alberto Fujimori. The incident occurred two days after the Shining Path's
Tarata bombing left over 40 dead in Lima Province.
</item 9>

<item 10>
Larry Alcala
He was born on August 18, 1926 to Ernesto Alcala and Elpidia Zarate in Daraga, Albay. Through a scholarship from Manila Times granted by the publisher Ramón
Roces, he obtained a degree of Bachelor of Fine Arts in Painting at the University of the Philippines (UP) in 1950. He became a professor at the same university
from 1951 to 1981. He also received the Australian Cultural Award accompanied by a travel study grant in 1975.
</item 10>

<item 11>
Lyall Stuart Scott
Lyall Stuart Scott was educated at the High School of Glasgow and Strathallan School, Perthshire; graduating from the University of Glasgow in 1943. Thereafter,
he joined the Royal Army Medical Corps, serving in Italy and Austria, where he was appointed Deputy Assistant Director of Medical Services for the Eighth Army.
</item 11>

<item 12>
Governor-General of the Philippines
Governor - General of the Philippines Residence Fort San Pedro (1565 -- 1572) Palacio del Gobernador (1572 -- 1863) Malacañang Palace (1863 -- 1945) Mansion
House (1942 -- 1945) Appointer Viceroy of New Spain Monarch of Spain Monarch of Great Britain President of the United States Emperor of Japan Precursor Various,
the barangay system Formation 27 April 1565 First holder Miguel López de Legazpi (under Spain) Dawsonne Drake (under Great Britain) Wesley Merritt (under the
United States) Masaharu Homma (under Japan) Final holder Diego de los Ríos (under Spain) Dawsonne Drake (under Great Britain) Frank Murphy (under the United
States) Tomoyuki Yamashita (under Japan) Abolished 6 October 1945 Succession President of the Philippines
</item 12>

<item 13>
Franco-Prussian War
In addition, the Prussian military education system was superior to the French model; Prussian staff officers were trained to exhibit initiative and independent
thinking. Indeed, this was Moltke's expectation. The French, meanwhile, suffered from an education and promotion system that stifled intellectual development.
According to the military historian Dallas Irvine, the system "was almost completely effective in excluding the army's brain power from the staff and high
command. To the resulting lack of intelligence at the top can be ascribed all the inexcusable defects of French military policy."
</item 13>

<item 14>
Philip Hallie
Philip Paul Hallie (1922–1994) was an author, philosopher and professor at Wesleyan University for 32 years. During World War II he served in the US Army. His
degrees were from Harvard, Oxford (where he was a Rhodes Scholar at Jesus College from 1949 to 1951) and Grinnell College.
</item 14>

<item 15>
Paolo Manalo
Paolo Manalo is a Filipino poet who teaches at the College of Arts and Letters, University of the Philippines. For a time he served as the literary editor of
the Philippines Free Press.
</item 15>

<item 16>
José Enrique Varela
José Enrique Varela Iglesias, 1st Marquis of San Fernando de Varela (April 17, 1891 – March 24, 1951) was a Spanish military officer noted for his role as a
Nationalist commander in the Spanish Civil War.
</item 16>

<item 17>
Ko Sung-kuk
During his career as an instructor for the Political Science Department at Korea University, the authorities sentenced Ko Sung-kuk to 3 years of imprisonment,
and to a 3-year suspension of teaching license under the National Security Act on November 27, 1986.
</item 17>

<item 18>
Battle of Baguio (1945)
The Battle of Baguio (Filipino: "Labanan sa Baguio" Ilocano: "Gubat ti Baguio") occurred between 21 February and 26 April 1945, and was part of the greater
Luzon campaign during the Allied liberation of the Philippines at the end of World War II. During the battle, American and Philippine forces recaptured the city
of Baguio on the island of Luzon from a Japanese occupation force. One of the last tank engagements of the Philippine campaign took place during the battle.
Baguio later became the scene of the final surrender of Japanese forces in the Philippines in September 1945.
</item 18>

<item 19>
Jason Hu
Hu attended, then known as Big Tiger. He had relatively low friends, but that didn't matter. All that Jason Hu cared about was success. After graduating from
Taichung Municipal First High School, then known as Chu-jen (居仁, Hanyu Pinyin: Juren) High School, Jason Hu attended National Chengchi University where he
studied in the Diplomatic Studies Department, graduating in 1970. He attended the University of South Carolina from 1971–73 and pursued a master's degree in
international studies but had to withdraw due to his father's ailing health. He later studied in the United Kingdom, first to the University of Southampton,
where he studied International Relations, then to Balliol College, University of Oxford, where he received his PhD in International Relations in 1984.
</item 19>

<item 20>
Battle of Manila Bay
The Battle of Manila Bay took place on 1 May 1898, during the Spanish -- American War. The American Asiatic Squadron under Commodore George Dewey engaged and
destroyed the Spanish Pacific Squadron under Contraalmirante (Rear admiral) Patricio Montojo. The battle took place in Manila Bay in the Philippines, and was
the first major engagement of the Spanish -- American War. The battle was one of the most decisive naval battles in history and marked the end of the Spanish
colonial period in Philippine history.
</item 20>
=== END ITEM id=d64250d67761e7f8 ===
