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

=== ITEM id=94adbafc88add506 ===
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
Doi Chiang Dao
Doi Chiang Dao (, ), also known as Doi Luang Chiang Dao (, ), is a 2,175 m high mountain in Chiang Dao District of Chiang Mai Province, Thailand. It is one of
the highest peaks of the Daen Lao Range on the Thai side of the border.
</item 1>

<item 2>
Ou Reang Ov District
Ou Reang Ov District () is a district ("srok") located in Tboung Khmum Province, Cambodia. The district capital is Ou Reang Ov town located around 30 kilometres
south of the provincial capital of Kampong Cham by road. Ou Reang Ov lies on the border where Tboung Khmum, Kampong Cham and Prey Veng provinces meet; the town
of Prey Veng is only 42 kilometres away by road.
</item 2>

<item 3>
Nahe mine
The Nahe mine is a large potash mine located in southern Laos in Khammouane Province. Nahe represents one of the largest potash reserves in Laos having
estimated reserves of 226 million tonnes of ore grading 17.5% potassium chloride.
</item 3>

<item 4>
Moorea-Maiao
Moorea-Maiao is a commune of French Polynesia, an overseas territory of France in the Pacific Ocean. The commune is in the administrative subdivision of the
Windward Islands. At the 2017 census it had a population of 17,816.
</item 4>

<item 5>
Ap Lo Chun
Ap Lo Chun () is a small island in the New Territories of Hong Kong. It is located in Ap Chau Bay () between Ap Chau in the east and Sai Ap Chau in the west,
with the islet of Ap Tan Pai nearby in the northeast. It is under the administration of North District.
</item 5>

<item 6>
Lung Leng
Lung Leng is an archaeological site located in Sa Binh commune, Sa Thầy District, Kon Tum Province of the Central Highlands region of Vietnam.
</item 6>

<item 7>
South Central Coast
South Central Coast (Vietnamese: Duyên hải Nam Trung Bộ) is one of the regions of Vietnam. It consists of the independent municipality of Đà Nẵng and seven
other provinces. The two southern provinces Ninh Thuận and Bình Thuận are sometimes seen as part of the Southeast region.The Paracel Islands (Hoàng Sa
District), and Spratly Islands (Trường Sa District), are also part of this region.
</item 7>

<item 8>
Chongzuo
Chóngzuǒ (; ) is a prefecture-level city in the south of Guangxi Zhuang Autonomous Region along the Sino-Vietnamese border. It is home to one of China's largest
Zhuang populations.
</item 8>

<item 9>
Ban Nampo
Ban Nampo is a village in Vientiane Province, Laos. It is located north along Route 13 from Vang Vieng, not far from the eastern bank of the Nam Song River. The
Nam Po River flows into the Nam Song to the south. To the north is the village of Pak Pok.
</item 9>

<item 10>
Phommathat
Phommathat was the fourth king of Lan Xang (Laos) (ruled 1428–1429). He was Lan Kham Deng's oldest son. He was king for only 10 months. He was assassinated by
Nang Keo Phimpha. He was succeeded by Yukhon.
</item 10>

<item 11>
Vajiralongkorn Dam
Vajiralongkorn Dam (; ), also called the Khao Laem Dam (), is a concrete-faced rock-fill dam (CFRD) in Thong Pha Phum District in Kanchanaburi, Thailand. The
dam lies across the Khwae Noi River (River Kwai) and was renamed Vajiralongkorn Dam after King Vajiralongkorn on 13 July 2001 when he was crown prince.
Vajiralongkorn Dam is Thailand's first CFRD and supplies a 300 MW hydroelectric power station with water. The dam was built and is managed by the Electricity
Generating Authority of Thailand (EGAT).
</item 11>

<item 12>
Pong Noi
Pong Noi () is a village and "tambon" (sub-district) of Doi Luang District, in Chiang Rai Province, Thailand. In 2005 it had a population of 4,928 people. The
"tambon" contains 10 villages.
</item 12>

<item 13>
A Lưới District
A Lưới is a rural district of Thừa Thiên-Huế Province in the North Central Coast region of Vietnam. It is located west in the highly mountainous area of A Shau
Valley bordering Laos. The population includes many Bru, Hoa and Tà Ôi people. As of 2003 the district had a population of 38,616. The district covers an area
of 1,229 km² and its capital lies at A Lưới, a former French airfield, later used by the Americans in Operation Delaware and then by the North Vietnamese for
courier flights.
</item 13>

<item 14>
Viengthong District, Houaphanh
Viengthong is a district ("muang") of Houaphanh Province in northeastern Laos. It is the gateway to the Nam Et-Phou Louey National Protected Area (NPA), which
is home to a number of endangered species including tigers. The park headquarters are in the town.
</item 14>

<item 15>
A Lim
A Lim is a village in south-eastern Laos near the border with Vietnam. It is located in Kaleum District in Sekong Province.
</item 15>

<item 16>
Kon Ka Kinh National Park
Kon Ka Kinh National Park () is a national park of Vietnam, established by the decision (167/2002/QĐ-TTg) on November 25, 2002 of the then Prime Minister, Phan
Văn Khải.
</item 16>

<item 17>
Nam Theun
Nam Theun, also known as Khading, is a river in Laos, in Khammouane and Bolikhamsai Provinces. Together with its tributaries Nam One, Nam Noy, and Nam Theun it
has total length of and drains an area of . "Nam Theun" is also three options for large dams on the same river, called Nam Theun 1, Nam Theun 1-2 and Nam Theun
2. Nam Theun 2, which was considered the most economic of the three options, is in operation.
</item 17>

<item 18>
Thailand
Thailand (/ ˈtaɪlænd / TY - land), officially the Kingdom of Thailand and formerly known as Siam, is a country at the center of the Southeast Asian Indochinese
peninsula composed of 76 provinces. At 513,120 km (198,120 sq mi) and over 68 million people, Thailand is the world's 50th largest country by total area and the
21st-most - populous country. The capital and largest city is Bangkok, a special administrative area. Thailand is bordered to the north by Myanmar and Laos, to
the east by Laos and Cambodia, to the south by the Gulf of Thailand and Malaysia, and to the west by the Andaman Sea and the southern extremity of Myanmar. Its
maritime boundaries include Vietnam in the Gulf of Thailand to the southeast, and Indonesia and India on the Andaman Sea to the southwest. Although nominally a
constitutional monarchy and parliamentary democracy, the most recent coup in 2014 established a de facto military dictatorship.
</item 18>

<item 19>
Vietnamese đồng
In 1985, notes were introduced in denominations of 5 hào, 1, 2, 5, 10, 20, 30, 50, 100, and 500 đồng. As inflation became endemic, these first banknotes were
followed by 200, 1,000, 2,000, and 5,000 đồng notes in 1987, by 10,000 and 50,000 đồng notes in 1990, by a 20,000 đồng note in 1991, a 100,000 đồng note in
1994, a 500,000 đồng note in 2003, and a 200,000 đồng note in 2006. Banknotes with denominations of 5,000 đồng and under have been discontinued from production,
but as of 2015 are still in wide circulation.Five banknote series have appeared. Except for the current series, dated 2003, all were confusing to the user,
lacking unified themes and coordination in their designs.
</item 19>

<item 20>
Phan Huy Quát
Phan Huy Quát (Hà Tĩnh Province, 12 June 1908 – 27 April 1979) served as acting Prime Minister of the State of Vietnam and also as Prime Minister of the
Republic of Vietnam.
</item 20>

<item 21>
Phú Lương (mountain)
Phu Luong is a mountain in Vietnam. It has an elevation of above sea level. With a topographic prominence of it is the fourth most prominent peak in Indochina
(comprising Vietnam, Laos, and Cambodia). Phu Luong is located within the Sơn La Province of Vietnam.
</item 21>

<item 22>
Love Around
"Love Around" was filmed entirely on location in Taiwan. Asia FM 92.7, the radio station depicted in the drama is an actual free to air radio station in Taiwan
with its headquarters and broadcasting station in Taoyuan City, Taoyuan County. The building and set used in the drama to depict the radio station is actually
an office building located at 257 Xinhu 2nd Rd., Neihu District, Taipei City, which is only a few blocks from Sanlih's broadcasting headquarters in the Neihu
District of Taipei. The resort that Zhou Zhen owns is the former "Leo Ocean Resort" now called "EHR Hotels & Resorts Yilan", located in Yilan County. The homes
of both main lead characters are located in the newly developed area of Danshui District New Taipei City.
</item 22>

<item 23>
That Dam
That Dam (Lao ທາດດຳ, meaning Black Stupa) is a large stupa located in Vientiane, Laos. Many Laotians believe it is inhabited by a seven-headed nāga who tried to
protect them from an invasion by the Siamese army in 1827.
</item 23>

<item 24>
Krouch Chhmar District
Krouch Chhmar District () is a district ("srok") located in Tboung Khmum Province, Cambodia. The district capital is Krouch Chhmar town located around 35
kilometres north east of the provincial capital of Kampong Cham by water. The Mekong River forms western and northern borders of the districts and includes the
Mekong island of Koh Pir in its area. Not surprisingly, communities in this isolated district are mostly clustered along the banks of the river and boats are an
important form of transport.
</item 24>

<item 25>
Vat Yotkeo
Vat Yotkeo was a temple in Laos which was built between during the rule of King Sai Setthathirat. It was destroyed in 1828 by the Thais, who burned and pillaged
Vientiane following the defeat of the last king of the Vientiane dynasty of Lan Xang, Chao Anouvong.
</item 25>

<item 26>
Chol Kiri District
Chol Kiri District () is a district ("srok") in the east of Kampong Chhnang Province, in central Cambodia. The district capital is Chol Kiri town located around
8 kilometres south of the provincial capital of Kampong Chhnang by road. Chol Kiri District is the easternmost district of Kampong Chhnang. The district shares
a border with Kampong Thom and Kampong Cham provinces to the east. Most of the district is low lying floodplain and the Tonlé Sap river runs through the
district roughly from north to south. This proximity to the river and the lack of high land make Chol Kiri one of the most flood prone districts in the country.
The Kampong Chhnang Department of Development has estimated that both Chol Kiri and Kampong Leaeng districts are flooded for six months of the year and that
after the floodwaters have receded drinking water sources are left contaminated.
</item 26>

<item 27>
Route 3 (Laos)
Route 3 is an important link in the north of Laos between China and Thailand. The 197 km route begins in the provincial capital Luang Namtha, Louang Namtha
Province, Laos. It runs southwestwards reaching the provincial capital of Ban Houayxay, Bokeo Province, on river Mekong. On completion of the Fourth Thai-Lao
Friendship Bridge it will end there. China is interested in improving traffic routes to Southeast Asia, to be financed with together with Thailand. China has
the main share in the expansion of highways in Laos. The Laotian section is part of the Kunming–Bangkok Expressway, which is part of the Asian Highway AH3.
</item 27>

<item 28>
Kon Tum Province
Kon Tum Province lies in the Central Highlands region of Vietnam and shares borders with Laos and Cambodia. It has an area of 9,934 square km and a population
of approximately 530,000. The economy is primarily agricultural.
</item 28>

<item 29>
Ban Pakpo
Ban Pakpo, also Pak Pok or Pakpo, is a village in Vientiane Province, Laos. It is located north along Route 13 from Vang Vieng, not far from the eastern bank of
the Nam Song River. To the northwest of the village is the Tham Pha Thao cave and the Tham Sang Triangle of four caves.
</item 29>

<item 30>
Ban Pha Tang
Ban Pha Tang or Ban Phatang is a small town in Vientiane Province, Laos. It is located north along Route 13 from Vang Vieng, north of Ban Pakpo, on the bank of
the Nam Song River. From Ban Pha Tang, the road climbs steeply to Ban Phahom, Ban Thieng and Muang Kasi. Lonely Planet describes it as a "pretty riverside
village named after Pha Tang, a towering limestone cliff. The town's bridge offers a very photogenic view of its namesake." Phatang Resort lies to the south of
the settlement.
</item 30>

<item 31>
Khong Island
Khong Island or Don Khong is the largest island and the seat of administration in the Si Phan Don riverine archipelago located in the Mekong River, Khong
District, Champasak Province, southern Laos.
</item 31>

<item 32>
Zone 5 Military Museum, Danang
The Zone 5 Military Museum (Bao Tang Khu 5) is a military museum located at 3 Duy Tân, Da Nang, Vietnam. It covers all Vietnamese resistance to foreign
occupation from the Chinese occupation, the First Indochina War with the French, the Vietnam War and the current standoff with China over the Spratly Islands
and the Paracel Islands.
</item 32>

<item 33>
Laotian diaspora
The Laotian diaspora consists of roughly 800,000 (2.5 million estimated 2018 by Seangdao Somsy LHK LLX) people, both descendants of early emigrants from Laos,
as well as more recent refugees who escaped the country following its communist takeover as a result of the Laotian Civil War. The overwhelming majority of
overseas Laotians live in just three countries: Thailand, the United States, and France.
</item 33>

<item 34>
Nong Nam Sai, Sikhio
Nong Nam Sai (หนองน้ำใส) is a sub-district, ("Tambon"), in the Sikhio District of Nakhon Ratchasima Province, Thailand. It was created in 1996, and covers
101 km², 18 villages, and 12,443 citizens.
</item 34>

<item 35>
History of Vietnam
In 207 BC, Qin warlord Triệu Đà (pinyin: Zhao Tuo) established his own independent kingdom in present - day Guangdong / Guangxi area. He proclaimed his new
kingdom as Nam Việt (pinyin: Nanyue), starting the Triệu dynasty. Triệu Đà later appointed himself a commandant of central Guangdong, closing the borders and
conquering neighboring districts and titled himself ``King of Nam Viet ''In 179 BC, he defeated King An Dương Vương and annexed Âu Lạc.
</item 35>

<item 36>
Freeflight International Airport
Freeflight International Airport, also known as Dyess Army Airfield, is a military airbase at Roi-Namur on Kwajalein Atoll, Marshall Islands. It is owned by the
United States Army. This airport is assigned the location identifier ROI by the FAA, but has received no designation by the IATA.
</item 36>

<item 37>
Lâm Quang Thi
Lieutenant General Lâm Quang Thi (born 1932) was a senior military officer in the Army of the Republic of Vietnam during the Vietnam War.
</item 37>

<item 38>
Tambao
Tambao is a Manganese deposit and potential mine site in the Oudalan Province, located in the Sahel Region, which the far northeastern part of Burkina Faso.
Tambao has been estimated, when exploited, to be one of the largest deposits in the region. Its development, a major priority of the Burkinabe state, has been
an on and off project since the 1990s. Barely served by roads or other infrastructure, the Tambao reserves are some north of Kaya and northeast of the capital,
namely Ouagadougou. The Tambao Airport has been recently built to serve the deposit and the corresponding villages.
</item 38>

<item 39>
Air Force Armament Museum
The Air Force Armament Museum, adjacent to Eglin Air Force Base, Florida, is the only facility in the U.S. dedicated to the display of Air Force armament.
Founded in 1975, it was originally located in a converted gymnasium on the northeastern edge of the Eglin main base, adjacent to Valparaiso, Florida.
</item 39>

<item 40>
Nam Nao National Park
Nam Nao National Park is a protected area in Nam Nao District, Phetchabun Province in northern Thailand. It is east of Lom Sak District.
</item 40>

<item 41>
Muang Kham, Chiang Rai
Muang Kham () is a village and "tambon" (subdistrict) of Phan District, in Chiang Rai Province, Thailand. In 2005 it had a total population of 8837 people. The
"tambon" contains 17 villages.
</item 41>

<item 42>
Ban Sam Ruen
Ban Sam Ruen (Thai: บ้านสามเรือน) is a village in the Nakhon Pa Mak subdistrict of Amphoe Bang Krathum District of Phitsanulok Province, Thailand.
</item 42>

<item 43>
Moitaka
Moitaka is a suburb of Port Moresby, the capital city of Papua New Guinea. It contains the Moitaka Wildlife Sanctuary.
</item 43>

<item 44>
2008 Summer Olympics torch relay
Thailand: The April 18 relay through Bangkok was the Olympic flame's first visit to Thailand. The relay covered just over 10 km, and included Bangkok's
Chinatown. The torch was carried past Democracy Monument, Chitralada Palace and a number of other city landmarks. M.R. Narisa Chakrabongse, Green World
Foundation (GWF) chairwoman, withdrew from the torch-running ceremony, protesting against China's actions in Tibet. Several hundred protesters were present,
along with Olympic supporters. Thai authorities threatened to arrest foreign protesters and ban them from future entry into Thailand. A coalition of Thai human
rights groups announced that it would organise a "small demonstration" during the relay, and several hundred people did indeed take part in protests, facing
Beijing supporters. Intended torchbearer Mom Rajawongse Narissara Chakrabongse boycotted the relay, to protest against China's actions in Tibet. In Bangkok,
students told the media that the Chinese Embassy provided them with transportation and gave them shirts to wear.
</item 44>

<item 45>
Nam Khan
Nam Khan is a river in Laos. It flows through Luang Prabang. It is a major tributary of the river Mekong, with which it joins at Luang Prabang.
</item 45>

<item 46>
Choeng Doi
Choeng Doi () is a "tambon" (sub-district) of Doi Saket District, in Chiang Mai Province, Thailand. In 2005 it had a population of 10,750 people. The "tambon"
contains 13 villages.
</item 46>

<item 47>
Southeast Asia
The climate in Southeast Asia is mainly tropical–hot and humid all year round with plentiful rainfall. Northern Vietnam and the Myanmar Himalayas are the only
regions in Southeast Asia that feature a subtropical climate, which has a cold winter with snow. The majority of Southeast Asia has a wet and dry season caused
by seasonal shift in winds or monsoon. The tropical rain belt causes additional rainfall during the monsoon season. The rain forest is the second largest on
earth (with the Amazon being the largest). An exception to this type of climate and vegetation is the mountain areas in the northern region, where high
altitudes lead to milder temperatures and drier landscape. Other parts fall out of this climate because they are desert like.
</item 47>

<item 48>
Sepon mine
The Sepon mine is one of the largest gold mines in Laos and in the world. The mine is located in the south of the country in Savannakhet Province. The mine has
estimated reserves of 7.65 million oz of gold.
</item 48>

<item 49>
Geography of Myanmar
Myanmar (also known as Burma) is the northwestern-most country of mainland Southeast Asia, bordering China, India, Bangladesh, Thailand and Laos. It lies along
the Indian and Eurasian Plates, to the southeast of the Himalayas. To its west is the Bay of Bengal and to its south is the Andaman Sea. It is strategically
located near major Indian Ocean shipping lanes.
</item 49>

<item 50>
Battle of Vĩnh Yên
The Battle of Vĩnh Yên (), also called Tran Hung Dao Campaign by Vietminh, which occurred from 13 to 17 January 1951, was a major engagement in the First
Indochina War between the French Union and the Việt Minh. The French Union forces, led by World War II hero Jean de Lattre de Tassigny, inflicted a decisive
defeat on the Việt Minh forces, which were commanded by Võ Nguyên Giáp. The victory marked a turn in the tide of the war, which was previously characterized by
a number of Việt Minh victories.
</item 50>

<item 51>
Khong District, Laos
Khong is a district ("muang") of Champassack Province in southwestern Laos. The district borders Cambodia in the far south and is famous for the Khonephapheng
Waterfalls and the Si Phan Don (4000 Islands) area.
</item 51>

<item 52>
VTV2
Launched on 1 January 1990, VTV2 is dedicated to the broadcast of education and cultural programs. Since 1 January 2012, the channel has broadcast for 24 hours
a day. In 1993, Vietnam Television signed an accord with Canal France Television of France Télévisions to broadcast selected programs of the latter channel.
This channel has broadcasting HDTV version from 19 May 2015.
</item 52>

<item 53>
Piang Luang
Piang Luang () is a "tambon" (subdistrict) of Wiang Haeng District, in Chiang Mai Province, Thailand. In 2005 it had a total population of 16,757 people. The
"tambon" contains 9 villages. The town lies near the border with Shan State, Burma.
</item 53>

<item 54>
Sa Thầy District
Sa Thầy is a rural district of Kon Tum Province in the Central Highlands region of Vietnam. This is a very mountainous district, with many hydro electric dam
projects located along the major rivers. The district has one of the lowest population densities in Vietnam. As of 2003 the district had a population of 29,605.
The district covers an area of 2,412 km². The district capital lies at Sa Thầy.
</item 54>

<item 55>
Mueang Phan
Mueang Phan () is a village and "tambon" (subdistrict) of Phan District, in Chiang Rai Province, Thailand. In 2005 it had a total population of 19,326 people.
The "tambon" contains 25 villages.
</item 55>

<item 56>
Grand Palace
The Grand Palace (, ) is a complex of buildings at the heart of Bangkok, Thailand. The palace has been the official residence of the Kings of Siam (and later
Thailand) since 1782. The king, his court, and his royal government were based on the grounds of the palace until 1925. King Bhumibol Adulyadej (Rama IX),
resided at the Chitralada Royal Villa and his successor King Vajiralongkorn (Rama X) at the Amphorn Sathan Residential Hall, both in the Dusit Palace, but the
Grand Palace is still used for official events. Several royal ceremonies and state functions are held within the walls of the palace every year. The palace is
one of the most popular tourist attractions in Thailand.
</item 56>

<item 57>
Koh Sotin District
Koh Sotin District () is a district ("srok") located in Kampong Cham Province, Cambodia. The district capital is Chi Haer town located around 10 kilometres
south of the provincial capital of Kampong Cham by water, but some 42 kilometres by road. The district borders on the southern bank of the Mekong River and
includes the islands of Koh Sothin and Koh Mitt in its area.
</item 57>

<item 58>
A Don
A Don is a village in south-eastern Laos near the border with Vietnam. It is located in Kaleum District in Sekong Province.
</item 58>

<item 59>
Lâm Đồng Province
Lâm Đồng () is a province located in the Central Highlands () region of Vietnam. Its capital is Da Lat. Lâm Đồng borders Khánh Hòa Province and Ninh Thuận
Province to the east, Đồng Nai Province to the southwest, Bình Thuận Province to the southeast, Đắk Lắk Province to the north, and Đắk Nông Province to the
northwest. It is the only Central Highlands province which does not share its western border with Cambodia.
</item 59>

<item 60>
Majura Training Area
The Majura Training Area (MTA) is a facility belonging to the Australian Department of Defence located to the east of Mount Majura in the Majura district in the
Australian Capital Territory, Australia. The MTA is used primarily by the Australian Army for the conduct of field exercises and weapon qualification shoots.
The MTA is located near to the Royal Military College, Duntroon and the Australian Defence Force Academy and is frequently used by these training
establishments. Accommodation and support on the range is through 'Camp Blake', which consists of headquarters buildings, Q-Store, Mess, Staff accommodation and
amenities and trainee accommodation and amenities.
</item 60>

<item 61>
Museum of Trade Ceramics
The Museum of Trade Ceramics is located in Hoi An, central Vietnam. It is a museum showcasing the origins and history of the town and the region in the context
of historic trade and relationships with foreign nations such as China, India, Japan, the Philippines and Thailand. The building housing the museum is itself an
attractively restored traditional wooden house of Hoi An's old quarter, which, on account of design similarity and a historically significant local Japanese
trading community, is likened to those of Kyoto.
</item 61>

<item 62>
Siaogang District
Siaogang District () is the southernmost district of Kaohsiung City in southern Taiwan. The second largest airport in Taiwan, Kaohsiung International Airport,
is located here.
</item 62>

<item 63>
Xe Kaman River
The Xe Kaman is a river of southeastern Laos. It flows through the Dong Ampham National Biodiversity Conservation Area of Attapeu Province. The river is known
to have populations of dolphins. The area is being destroyed by a dam being built on the river. The village of Ban Hin Dam lies on the river and is where boat
trips are launched.
</item 63>

<item 64>
Bhotewodar
Bhotewodar,one of the main cities of Lamjung District. which is identified as the gateway of East Lamjung lies in the Gandaki zone, Nepal.It was named as
Bhotewodar as there was a cave (odhar) in this place where Bhotais used to take shelter during the winter time and used to sell their goods. So,it was named as
Bhotewodar later. It has three government schools and three private boarding schools. Bhakti Namuna Higher Secondary School was established in 2024 B.S.
Students can get education up to diploma level herein. It has got all kind of facilities like electricity, transportation, communication, health and so on. The
climate is very fine to settle. It lies near the Marsyangdi river. It has Middle Marsyangdi Hydropower House. Newars are the first inhabitants of this place.
Later on people from gurung community,Brahmin community chhetri community also have settled here. At the time of the 2001 Nepal census it had a population of
5897.
</item 64>

<item 65>
Lumaco
Lumaco is a town and commune in Malleco Province in the Araucanía Region of Chile. Its name in Mapudungun means "water of "luma"". Lumaco is located to
northeast of Temuco and from Angol. It shares a boundary to the north with the communes of Purén and Los Sauces, to the east with Traiguén and Galvarino, to the
south with Cholchol and Carahue in Cautin Province, and the west with Tirúa and Contulmo in the Arauco Province of the Biobío Region.
</item 65>

<item 66>
American Thermos Bottle Company Laurel Hill Plant
The American Thermos Bottle Company Laurel Hill Plant, located in the Laurel Hill section of Norwich, Connecticut, in the United States, includes 11
contributing buildings and two other contributing structures. The original plant was built during 1912–13 and used a historic Italianate house as a company
office building. The plant was the primary factory where Thermos brand vacuum flask bottles were manufactured from 1913 to 1984. The plant is historically
significant to its connection to the Thermos Company and the history of Norwich. The complex is architecturally significant because it displays the adaptive use
of industrial mill design to new industry. It was added to the National Register of Historic Places in 1989.
</item 66>

<item 67>
Pak Tam Chung
Pak Tam Chung () is an area in the southern part of the Sai Kung Peninsula in the New Territories of Hong Kong. It is administratively under the Sai Kung
District.
</item 67>

<item 68>
East Timor
Democratic Republic of Timor - Leste Repúblika Demokrátika Timór Lorosa'e (Tetum) República Democrática de Timor - Leste (Portuguese) Flag Coat of arms Motto:
Unidade, Acção, Progresso (Portuguese) Unidade, Asaun, Progresu (Tetum) (English: ``Unity, Action, Progress '') Anthem: Pátria (Portuguese) (English:``
Fatherland'') Capital and largest city Dili 8 ° 20 ′ S 125 ° 20 ′ E ﻿ / ﻿ 8.34 ° S 125.34 ° E ﻿ / - 8.34; 125.34 Coordinates: 8 ° 20 ′ S 125 ° 20 ′ E ﻿ / ﻿ 8.34
° S 125.34 ° E ﻿ / - 8.34; 125.
</item 68>

<item 69>
Dwight D. Eisenhower
In late 1954, Gen. J. Lawton Collins was made ambassador to "Free Vietnam" (the term South Vietnam came into use in 1955), effectively elevating the country to
sovereign status. Collins' instructions were to support the leader Ngo Dinh Diem in subverting communism, by helping him to build an army and wage a military
campaign. In February 1955, Eisenhower dispatched the first American soldiers to Vietnam as military advisors to Diem's army. After Diem announced the formation
of the Republic of Vietnam (RVN, commonly known as South Vietnam) in October, Eisenhower immediately recognized the new state and offered military, economic,
and technical assistance.
</item 69>

<item 70>
Cả River
The Cả River (Laotian: Nam Khan, Vietnamese: Sông Cả or better known as sông Lam or Lam River wikt:蓝) is a river in mainland Southeast Asia. It originates in
the Loi Mountains of Laos, crossing Laos's Xiangkhouang Province, Vietnam's Nghệ An and Hà Tĩnh provinces and empties into the Gulf of Tonkin, on the North
Central Coast of Vietnam, after a 512 km journey. The Cả River zone is classified as 300 km by the Vietnam Geographical Survey. The Bến Thủy bridge, crossing
into Bến Thủy, Vinh, crosses the Cả River on its Cửa Hội estuary.
</item 70>

<item 71>
Phù Yên District
Phú Yên is a rural district of Sơn La Province in the Northwest region of Vietnam. As of 2003, the district had a population of 103,459. The district covers an
area of 1,227 km². The district capital lies at Phú Yên.
</item 71>

<item 72>
An Phú District
An Phú is a district of An Giang Province in the Mekong Delta region of Vietnam on the border with Cambodia. An Phú juts out at the western edge of Vietnam into
Cambodia. As of 2003 the district had a population of 178,613. The district covers an area of 226 km². The district capital lies at An Phú town.
</item 72>

<item 73>
Myanmar
Myanmar is divided into seven states (ပြည်နယ်) and seven regions (တိုင်းဒေသကြီး), formerly called divisions. Regions are predominantly Bamar (that is, mainly
inhabited by the dominant ethnic group). States, in essence, are regions that are home to particular ethnic minorities. The administrative divisions are further
subdivided into districts, which are further subdivided into townships, wards, and villages.
</item 73>

<item 74>
Lam Takhong Dam
The Lam Takhong Dam (; ) is an embankment dam on the Lam Takhong River between Pak Chong District and Sikhio District in Nakhon Ratchasima Province, Thailand.
The dam was originally constructed in 1974 for the purposes of irrigation and water supply but after 2002, its water storage also serves as the lower reservoir
for the Lam Takhong pumped storage power plant, Thailand's first power plant of that type.
</item 74>

<item 75>
Ban Pae
Ban Pae () is a "tambon" (sub-district) of Chom Thong District, in Chiang Mai Province, Thailand. In 2005 it had a population of 12,050 people. The "tambon"
contains 18 villages.
</item 75>

<item 76>
Tham Non
Tham Non is a cave to the north of Vang Vieng, Laos. It is located in close proximity to the Nam Song River.
</item 76>

<item 77>
Trammels, Missouri City, Texas
Trammels was an unincorporated area near State Highway 6 in eastern Fort Bend County. The one-time community was annexed by the municipality of Missouri City, a
Houston suburb. Trammels was located fourteen miles northeast of Richmond at the junction of a graded and drained road and Texas State Highway 6.
</item 77>

<item 78>
Thailand
Thailand (/ ˈtaɪlænd / TY - land), officially the Kingdom of Thailand and formerly known as Siam (until 1939 and again from 1946 to 1948), is a country at the
centre of the Indochinese peninsula in Southeast Asia. It is bordered to the north by Myanmar and Laos, to the east by Laos and Cambodia, to the south by the
Gulf of Thailand and Malaysia, and to the west by the Andaman Sea and the southern extremity of Myanmar. Its maritime boundaries include Vietnam in the Gulf of
Thailand to the southeast, and Indonesia and India on the Andaman Sea to the southwest. The capital and largest city is Bangkok. With around 69 million people,
Thailand is the 20th-most - populous country in the world.
</item 78>

<item 79>
San Sali
San Sali () is a village and "tambon" (subdistrict) of Wiang Pa Pao District, in Chiang Rai Province, Thailand. In 2005 it had a total population of 9051
people. The "tambon" contains 13 villages.
</item 79>

<item 80>
Mount Cẩn
núi Cẩn is a mountain of the Xuân Sơn National Park in Phú Thọ Province in northern Vietnam. It is the third highest point in the park at 1144 metres. The Park
also contains núi Voi and núi Ten.
</item 80>

<item 81>
A Magne
A Magne is a village in south-eastern Laos near the border with Vietnam. It is located in Sa Mouay District in Saravane Province.
</item 81>

<item 82>
Ban Hinlat
Ban Hinlat is a fishing village in Mounlapamok District, Champasak Province, in southern Laos. It is located near the border with Cambodia.
</item 82>

<item 83>
Dwight D. Eisenhower
Eisenhower responded to the French defeat with the formation of the SEATO (Southeast Asia Treaty Organization) Alliance with the U.K., France, New Zealand and
Australia in defense of Vietnam against communism. At that time the French and Chinese reconvened Geneva peace talks; Eisenhower agreed the U.S. would
participate only as an observer. After France and the Communists agreed to a partition of Vietnam, Eisenhower rejected the agreement, offering military and
economic aid to southern Vietnam. Ambrose argues that Eisenhower, by not participating in the Geneva agreement, had kept the U.S out of Vietnam; nevertheless,
with the formation of SEATO, he had in the end put the U.S. back into the conflict.
</item 83>

<item 84>
Na Khaulom
Na Khaulom or Ban Na Khaulom is a village in Bolikhamsai Province, in western Laos. It lies in Paksan District, to the east by road from Nong Boua and Paksan
near the border with Thailand.Na Khaulom is the eastern point of the road leading out of Paksan. At Na Khaulom the road splits north-south. The small town of
Borikham lies to the north.
</item 84>

<item 85>
Qing dynasty
Early during the Taiping Rebellion, Qing forces suffered a series of disastrous defeats culminating in the loss of the regional capital city of Nanjing in 1853.
Shortly thereafter, a Taiping expeditionary force penetrated as far north as the suburbs of Tianjin, the imperial heartlands. In desperation the Qing court
ordered a Chinese official, Zeng Guofan, to organize regional and village militias into an emergency army called tuanlian. Zeng Guofan's strategy was to rely on
local gentry to raise a new type of military organization from those provinces that the Taiping rebels directly threatened. This new force became known as the
Xiang Army, named after the Hunan region where it was raised. The Xiang Army was a hybrid of local militia and a standing army. It was given professional
training, but was paid for out of regional coffers and funds its commanders — mostly members of the Chinese gentry — could muster. The Xiang Army and its
successor, the Huai Army, created by Zeng Guofan's colleague and mentee Li Hongzhang, were collectively called the "Yong Ying" (Brave Camp).
</item 85>

<item 86>
Pacific War
The official policy of the U.S. Government is that Thailand was not an ally of the Axis, and that the United States was not at war with Thailand. The policy of
the U.S. Government ever since 1945 has been to treat Thailand not as a former enemy, but rather as a country which had been forced into certain actions by
Japanese blackmail, before being occupied by Japanese troops. Thailand has been treated by the United States in the same way as such other Axis-occupied
countries as Belgium, Czechoslovakia, Denmark, Greece, Norway, Poland, and the Netherlands.
</item 86>

<item 87>
Leaders of the Vietnam War
He left his country on a French steamer in 1911 and traveled extensively around the world participating actively in the Communist International before returning
to Vietnam in 1941. He then organized and led the Viet Minh to fight for Vietnamese Independence. He became more popular for his declaration of Vietnam
independence from France, which paraphrased a part of the U.S declaration of independence that says ``All men are created equal... ''Since 1945, he became a
prime minister and president of the Democratic Republic of Vietnam (North Vietnam). In the late 1950s, Ho Chi Minh organized another communist guerrilla
movement widely known as Viet Cong in South Vietnam.
</item 87>

<item 88>
Ho Chi Minh trail
Hồ Chí Minh Trail Southeastern Laos Ho Chi Minh Trail, 1967 Type Logistical system Site information Controlled by National Liberation Front Site history Built
1959 -- 1975 In use 1959 -- 1975 Battles / wars Operation Barrel Roll Operation Steel Tiger Operation Tiger Hound Operation Commando Hunt Cambodian Incursion
Operation Lam Son 719 Ho Chi Minh Campaign Operation Left Jab Operation Honorable Dragon Operation Diamond Arrow Project Copper Operation Phiboonpol Operation
Sayasila Operation Bedrock Operation Thao La Operation Black Lion Garrison information Past commanders Võ Bẩm Phan Trọng Tuệ Đồng Sỹ Nguyên Hoàng Thế Thiện
Garrison 5,000 -- 60,000
</item 88>

<item 89>
Tsili Tsili Airfield
Tsili Tsili (Tsile-Tsile) Airfield is a former World War II airfield in Morobe Province, Papua New Guinea. The airfield was abandoned after the war and today
has almost totally returned to its natural state.
</item 89>

<item 90>
A Doi
A Doi is a village in south-eastern Laos near the border with Vietnam. It is located in Kaleum District in Sekong Province.
</item 90>

<item 91>
Lumapas, Brunei-Muara
Lumapas is a mukim in the Brunei-Muara district of Brunei. It is located in the south of the Brunei-Muara district, bordering the water village mukims and Mukim
Kianggeh to the north, Mukim Kota Batu and Pulau Berambang (Kota Batu) to the north and east, Limbang, Sarawak (Malaysia) to the east and south, Mukim Pengkalan
Batu to the west and Mukim Kilanas to the west and north.
</item 91>

<item 92>
Quán Sứ Temple
Quán Sứ Temple (, is a Buddhist temple located at 73 Quan Su Street, Hanoi, Vietnam. The temple is the headquarters of the Buddhist Sangha of Vietnam.
</item 92>

<item 93>
Ban Kenpha
Ban Kenpha is a village in Houaphanh Province, northeastern Laos. It is to the northeast of Vieng Kham, not far from Muang Xon.
</item 93>

<item 94>
Lâm Thao District
Lâm Thao is a rural district of Phú Thọ Province in the Northeast region of Vietnam. As of 2003 the district had a population of 106,610. The district covers an
area of 115 km². The district capital lies at Lâm Thao.
</item 94>

<item 95>
Northeast (Vietnam)
The northern part junction with Vietnam-China border are the plateau (highland) turns from west to east are: Bắc Hà, Quản Bạ, Đồng Văn. Two first plateau has an
average elevation of 1000-1200m. Đồng Văn Plateau is 1600m. River and stream flowing through the plateau created a long and deep canyons. There are also some
small plain, which is Thất Khê, Lạng Sơn, Lộc Bình, Cao Bằng.
</item 95>

<item 96>
Pakxan
Paksane, Paksan or Muang Pakxan (Lao ປາກຊັນ) () is a town in Bolikhamsai Province, in western Laos. It is the capital of Paksan District. The Nam Xan River
joins the Mekong River at Paksan on the border with Thailand, opposite Bung Kan. Paksan is well connected to the south of Laos by Route 13.
</item 96>

<item 97>
Thới Bình District
Thới Bình is a rural district of Cà Mau Province in the Mekong Delta region of Vietnam. As of 2003 the district had a population of 138,763. The district covers
an area of 631 km². The district capital lies at Thới Bình. Thới Bình borders U Minh District to the west, Kiên Giang Province to the north, Bạc Liêu Province
to the east and northeast, and Cà Mau to the south.
</item 97>

<item 98>
Bang Bon District
Bang Bon (Thai: บางบอน, pronounced [bāːŋ bɔ̄ːn]) is one of the 50 districts (khet) of Bangkok, Thailand. Its neighbours, clockwise from north, are Bang Khae,
Phasi Charoen, Chom Thong, and Bang Khun Thian districts of Bangkok, Mueang Samut Sakhon District and Krathum Baen District of Samut Sakhon Province, and Nong
Khaem District of Bangkok.
</item 98>

<item 99>
Minhla, Bago
Minhla is a town and seat of Minhla Township, Tharrawaddy District, in the Bago Region of southern-central Myanmar. It lies approximately 20 kilometres south of
Okpho off National Highway 2. It is located roughly 155 kilometres north of Yangon. Its population in 1908 was 2553. Minhla was occupied during the Third
Anglo-Burmese War.
</item 99>

<item 100>
Guam
Guam (i/ˈɡwɑːm/ or /ˈɡwɒm/; Chamorro: Guåhån;[needs IPA] formally the Territory of Guam) is an unincorporated and organized territory of the United States.
Located in the northwestern Pacific Ocean, Guam is one of five American territories with an established civilian government. The capital city is Hagåtña, and
the most populous city is Dededo. In 2015, 161,785 people resided on Guam. Guamanians are American citizens by birth. Guam has an area of 544 km2 (210 sq mi)
and a density of 297/km² (770/sq mi). It is the largest and southernmost of the Mariana Islands, and the largest island in Micronesia. Among its municipalities,
Mongmong-Toto-Maite has the highest density at 1,425/km² (3,691/sq mi), whereas Inarajan and Umatac have the lowest density at 47/km² (119/sq mi). The highest
point is Mount Lamlam at 406 meters (1,332 ft) above sea level.
</item 100>
=== END ITEM id=94adbafc88add506 ===

=== ITEM id=f5245b6164ef04c9 ===
Gold sentences and facts:
Sentence 0: The post of Governor of Vatican City (Governatore dello Stato della Città del Vaticano in Italian) was held by Marchese Camillo Serafini from the foundation of the state in 1929 until his death in 1952. No successor was appointed, and the post itself was not mentioned in the Fundamental Law of Vatican City State issued by Pope John Paul II on 26 November 2000, which entered into force on 22 February 2001.
  Fact 0.0: The post of Governor of Vatican City was held by Marchese Camillo Serafini from the foundation of the state in 1929 until his death in 1952.
  Fact 0.1: No successor was appointed to the post of Governor of Vatican City.
  Fact 0.2: The post of Governor of Vatican City was not mentioned in the Fundamental Law of Vatican City State.
  Fact 0.3: The Fundamental Law of Vatican City State was issued by Pope John Paul II on 26 November 2000.
  Fact 0.4: The Fundamental Law of Vatican City State entered into force on 22 February 2001.
Sentence 1: Peter looks angry and is holding a knife pointed away from Christ, perhaps foreshadowing his violent reaction in Gethsemane during Jesus' arrest.
  Fact 1.0: Peter looks angry in the painting.
  Fact 1.1: Peter is holding a knife pointed away from Christ.
  Fact 1.2: The knife perhaps foreshadows Peter's violent reaction in Gethsemane during Jesus' arrest.
Sentence 2: The Papal Basilica of St. Peter in the Vatican (Italian: Basilica Papale di San Pietro in Vaticano), or simply St. Peter's Basilica (Latin: Basilica Sancti Petri), is an Italian Renaissance church in Vatican City, the papal enclave within the city of Rome.
  Fact 2.0: The Papal Basilica of St. Peter in the Vatican is also called St. Peter's Basilica.
  Fact 2.1: St. Peter's Basilica is an Italian Renaissance church.
  Fact 2.2: St. Peter's Basilica is in Vatican City.
  Fact 2.3: Vatican City is the papal enclave within the city of Rome.

Retrieved items:
<item 1>
Sant'Eustachio
Sant'Eustachio is a Roman Catholic titular church and minor basilica in Rome, named for the martyr Saint Eustace. It is located on Via di Sant'Eustachio in the
rione Sant'Eustachio, a block west of the Pantheon and via della Rotonda, and a block east of Sant'Ivo alla Sapienza and the Via della Dogana Vecchia.
</item 1>

<item 2>
Governor of Vatican City
The post of Governor of Vatican City (Governatore dello Stato della Città del Vaticano in Italian) was held by Marchese Camillo Serafini from the foundation of
the state in 1929 until his death in 1952. No successor was appointed, and the post itself was not mentioned in the Fundamental Law of Vatican City State issued
by Pope John Paul II on 26 November 2000, which entered into force on 22 February 2001.
</item 2>

<item 3>
Valencia
On 9 July 2006, during Mass at Valencia's Cathedral, Our Lady of the Forsaken Basilica, Pope Benedict XVI used, at the World Day of Families, the Santo Caliz, a
1st-century Middle-Eastern artifact that some Catholics believe is the Holy Grail. It was supposedly brought to that church by Emperor Valerian in the 3rd
century, after having been brought by St. Peter to Rome from Jerusalem. The Santo Caliz (Holy Chalice) is a simple, small stone cup. Its base was added in
Medieval Times and consists of fine gold, alabaster and gem stones.
</item 3>

<item 4>
Alatri Cathedral
Alatri Cathedral, otherwise the Basilica of Saint Paul (; "Basilica concattedrale di San Paolo apostolo"), is a Roman Catholic cathedral in Alatri, Lazio,
Italy, dedicated to Saint Paul. It was formerly the cathedral of the Diocese of Alatri. Since 30 September 1986 it has been a co-cathedral of the Diocese of
Anagni-Alatri. Pope Pius XII declared it a basilica minor on 10 September 1950.
</item 4>

<item 5>
The Last Supper (Leonardo)
Peter looks angry and is holding a knife pointed away from Christ, perhaps foreshadowing his violent reaction in Gethsemane during Jesus' arrest.
</item 5>

<item 6>
Reginald Pole
Reginald Pole (12 March 1500 -- 17 November 1558) was an English cardinal of the Roman Catholic Church and the last Roman Catholic Archbishop of Canterbury,
holding the office from 1556 to 1558, during the Counter Reformation.
</item 6>

<item 7>
Old St. Peter's Basilica
St. Peter's Basilica Basilica Sancti Petri 19th - century drawing of St. Peter's Basilica as it is thought to have looked around 1450. The Vatican Obelisk is on
the left, still standing on the spot where it was erected on the orders of the Emperor Caligula in 37 A.D. Basic information Geographic coordinates 41 ° 54 ′ 8
''N 12 ° 27 ′ 12'' E ﻿ / ﻿ 41.90222 ° N 12.45333 ° E ﻿ / 41.90222; 12.45333 Coordinates: 41 ° 54 ′ 8 ''N 12 ° 27 ′ 12'' E ﻿ / ﻿ 41.90222 ° N 12.45333 ° E ﻿ /
41.90222; 12.45333 Affiliation Roman Catholic Country Papal States Year consecrated c. 360 Ecclesiastical or organizational status Major basilica Architectural
description Architectural style Ancient Roman architecture Groundbreaking 326 - 333 (326 - 333) Completed c. 360 (c. 360)
</item 7>

<item 8>
Last Supper (del Castagno)
The Last Supper (1445–1450) is a fresco by the Italian Renaissance artist Andrea del Castagno, located in the refectory of the convent of Sant'Apollonia, now
the "Museo di Cenacolo di Sant'Apollonia", and accessed through a door on Via Ventisette Aprile at the corner with Santa Reparata, in Florence, region of
Tuscany. The painting depicts Jesus and the Apostles during the Last Supper, with Judas, unlike all the other apostles, sitting separately on the near side of
the table, as is common in depictions of the Last Supper in Christian art.
</item 8>

<item 9>
Governor-General of the Philippines
Governor - General of the Philippines Residence Fort San Pedro (1565 -- 1572) Palacio del Gobernador (1572 -- 1863) Malacañang Palace (1863 -- 1945) Mansion
House (1942 -- 1945) Appointer Viceroy of New Spain Monarch of Spain Monarch of Great Britain President of the United States Emperor of Japan Precursor Various,
the barangay system Formation 27 April 1565 First holder Miguel López de Legazpi (under Spain) Dawsonne Drake (under Great Britain) Wesley Merritt (under the
United States) Masaharu Homma (under Japan) Final holder Diego de los Ríos (under Spain) Dawsonne Drake (under Great Britain) Frank Murphy (under the United
States) Tomoyuki Yamashita (under Japan) Abolished 6 October 1945 Succession President of the Philippines
</item 9>

<item 10>
Pope Paul VI
In December 2013, Vatican officials approved a supposed miracle that was attributed to the intercession of the late pontiff which was the curing of an unborn
child in California, U.S.A in the 1990s. It was expected that Pope Francis would approve the miracle in the near future, thus, warranting the beatification of
the late pontiff. In February 2014, it was reported that the consulting Vatican theologians to the Congregation for the Causes of Saints recognized the miracle
attributed to the late pontiff.
</item 10>
=== END ITEM id=f5245b6164ef04c9 ===

=== ITEM id=b116b4bd040e1ec8 ===
Gold sentences and facts:
Sentence 0: The original U.S. version aired on ABC from August 16, 1999 to June 27, 2002, and was hosted by Regis Philbin. The daily syndicated version of the show began airing on September 16, 2002, and was hosted for eleven seasons by Meredith Vieira until May 31, 2013. Later hosts included Cedric the Entertainer in the 2013 -- 14 season, Terry Crews in the following season (2014 -- 15), and Chris Harrison, who began hosting on September 14, 2015.
  Fact 0.0: The original U.S. version of the show aired on ABC from August 16, 1999 to June 27, 2002.
  Fact 0.1: The original U.S. version of the show was hosted by Regis Philbin.
  Fact 0.2: The daily syndicated version of the show began airing on September 16, 2002.
  Fact 0.3: The daily syndicated version of the show was hosted for eleven seasons by Meredith Vieira until May 31, 2013.
  Fact 0.4: Later hosts included Cedric the Entertainer in the 2013–14 season.
  Fact 0.5: Terry Crews was the host in the following season, 2014–15.
  Fact 0.6: Chris Harrison began hosting the show on September 14, 2015.
Sentence 1: The Wild Women of Chastity Gulch is a 1982 American made-for-television western romantic comedy film directed by Philip Leacock and starring Priscilla Barnes, Lee Horsley, Joan Collins, Donny Osmond, Morgan Brittany and Lisa Whelchel. Executive produced by Aaron Spelling, it premiered on ABC on October 31, 1982 and was later syndicated to cable television for rebroadcast.
  Fact 1.0: The Wild Women of Chastity Gulch is a 1982 American made-for-television western romantic comedy film.
  Fact 1.1: The Wild Women of Chastity Gulch was directed by Philip Leacock.
  Fact 1.2: The Wild Women of Chastity Gulch starred Priscilla Barnes, Lee Horsley, Joan Collins, Donny Osmond, Morgan Brittany, and Lisa Whelchel.
  Fact 1.3: The Wild Women of Chastity Gulch was executive produced by Aaron Spelling.
  Fact 1.4: The Wild Women of Chastity Gulch premiered on ABC on October 31, 1982.
  Fact 1.5: The Wild Women of Chastity Gulch was later syndicated to cable television for rebroadcast.
Sentence 2: Aaron Spelling (April 22, 1923 – June 23, 2006) was an American film and television producer. Some of his works include the TV programs Charlie's Angels (1976–81), The Love Boat (1977–86), Hart to Hart (1979–84), Dynasty (1981–89), Beverly Hills, 90210 (1990–2000), 7th Heaven (1996–2007), and Charmed (1998–2006). He also served as producer of Mod Squad (1968-1973), The Rookies (1972-1976), and Sunset Beach (1997-1999).
  Fact 2.0: Aaron Spelling was born on April 22, 1923.
  Fact 2.1: Aaron Spelling died on June 23, 2006.
  Fact 2.2: Aaron Spelling was an American film and television producer.
  Fact 2.3: Aaron Spelling's works include the TV program Charlie's Angels (1976–81).
  Fact 2.4: Aaron Spelling's works include the TV program The Love Boat (1977–86).
  Fact 2.5: Aaron Spelling's works include the TV program Hart to Hart (1979–84).
  Fact 2.6: Aaron Spelling's works include the TV program Dynasty (1981–89).
  Fact 2.7: Aaron Spelling's works include the TV program Beverly Hills, 90210 (1990–2000).
  Fact 2.8: Aaron Spelling's works include the TV program 7th Heaven (1996–2007).
  Fact 2.9: Aaron Spelling's works include the TV program Charmed (1998–2006).
  Fact 2.10: Aaron Spelling served as producer of Mod Squad (1968–1973).
  Fact 2.11: Aaron Spelling served as producer of The Rookies (1972–1976).
  Fact 2.12: Aaron Spelling served as producer of Sunset Beach (1997–1999).

Retrieved items:
<item 1>
Chris Harrison
Christopher Bryan Harrison (born July 26, 1971) is an American television and game show host, best known for his role as host of the ABC reality television
dating show, The Bachelor since 2002, and its spin - offs The Bachelorette since 2003, Bachelor Pad from 2010 to 2012, Bachelor in Paradise since 2014, the
first season of Bachelor in Paradise: After Paradise in 2015, Bachelor Live in 2016, and The Bachelor Winter Games in 2018. He has also served as the host of
the syndicated version of Who Wants to Be a Millionaire? since 2015.
</item 1>

<item 2>
Just Men!
Just Men! is an American game show that aired on NBC Daytime from January 3 to April 1, 1983. The show starred Betty White, who won an Emmy award for her work
on the show, with Steve Day announcing.
</item 2>

<item 3>
I Love Money
I Love Money is an American reality television series airing on VH1 and produced by 51 Minds Entertainment, a subsidiary of Endemol, and is a spin-off of
"Flavor of Love", "Charm School", "I Love New York", "Rock of Love", "Real Chance of Love", "For the Love of Ray J", "Daisy of Love" and "Megan Wants a
Millionaire". Former contestants on these shows compete in physical and mental challenges, aiming for a $250,000 grand prize. Created by executive producers
Cris Abrego and Mark Cronin.
</item 3>

<item 4>
Josh Flagg
He is an original cast member on the show "Million Dollar Listing Los Angeles" on the Bravo television network. The show follows young real estate agents in Los
Angeles as they sell high-end homes. Flagg has been recognized by "The Wall Street Journal" as one of the top-ranked agents in California and nationally by
sales volume and as a top 25 real estate agent by "The Hollywood Reporter".
</item 4>

<item 5>
Thrill of a Lifetime
Thrill of a Lifetime is a television reality series (before that term was coined) created by Sidney M. Cohen (who also directed many of the episodes) and Willie
Stein. It was telecast from 1981 to 1988 in Canada on the CTV network. "Thrill of a Lifetime" gave viewers the chance to live their dreams, with thrills ranging
from daredevil adventures to the romantic. The program was hosted by Doug Paulson, with Teri Austin joining as co-host later in its run. One of the program's
more notable episodes was in its first season, when it arranged for an aspiring model named Shannon Tweed to pose for Playboy, which led to her becoming 1982's
Playmate of the Year and launching an acting career.
</item 5>

<item 6>
Who Wants to Be a Millionaire (American game show)
The original U.S. version aired on ABC from August 16, 1999 to June 27, 2002, and was hosted by Regis Philbin. The daily syndicated version of the show began
airing on September 16, 2002, and was hosted for eleven seasons by Meredith Vieira until May 31, 2013. Later hosts included Cedric the Entertainer in the 2013
-- 14 season, Terry Crews in the following season (2014 -- 15), and Chris Harrison, who began hosting on September 14, 2015.
</item 6>

<item 7>
Wild Case Files
Wild Case Files is a documentary television series that premiered in the United Kingdom in July 2006 on the National Geographic Channel.
</item 7>

<item 8>
The Chisholms
"The Chisholms" is akin to the unsuccessful 1977 NBC venture, "The Oregon Trail". In that series, Rod Taylor's character of Evan Thorpe, a widowed father,
leaves Illinois in 1842 to seek a new life for his three children in Oregon.
</item 8>

<item 9>
Celebrity Big Brother (American TV series)
Celebrity Big Brother, also known as Big Brother: Celebrity Edition, is a spin - off series of the American reality television series Big Brother. This season
aired during the winter of the 2017 -- 18 network television season on CBS and was the second U.S. Big Brother season to air outside the usual summer television
season, the first being Big Brother 9 in 2008. Julie Chen returned as host, with Allison Grodner and Rich Meehan returning as executive producers. The season
was produced by Fly on the Wall Entertainment in association with Endemol Shine North America. The season premiered on February 7, 2018.
</item 9>

<item 10>
Crook & Chase
Crook & Chase is an American television talk show hosted by Lorianne Crook and Charlie Chase, focusing primarily but not exclusively on country music.
</item 10>

<item 11>
Who Wants to Be a Millionaire?
Who Wants to Be a Millionaire? (informally Millionaire) is an international television game show franchise of British origin, created by David Briggs, Mike
Whitehill and Steven Knight. In its format, currently owned and licensed by Sony Pictures Television, large cash prizes are offered for correctly answering a
series of multiple - choice questions of increasing (or, in some cases, random) difficulty. The maximum cash prize (in the original British version) was one
million pounds. Most international versions offer a top prize of one million units of the local currency.
</item 11>

<item 12>
The Wild Women of Chastity Gulch
The Wild Women of Chastity Gulch is a 1982 American made-for-television western romantic comedy film directed by Philip Leacock and starring Priscilla Barnes,
Lee Horsley, Joan Collins, Donny Osmond, Morgan Brittany and Lisa Whelchel. Executive produced by Aaron Spelling, it premiered on ABC on October 31, 1982 and
was later syndicated to cable television for rebroadcast.
</item 12>

<item 13>
Heather Morgan
Heather Morgan is an American actress and comedian. She was a cast member and writer on "The Dana Carvey Show", writing and performing such notable skits as
Jenny and First Ladies as Dogs, the latter being called "one of the two or three funniest things on the show" by writer and producer Robert Smigel. Morgan
wrote, produced and starred in the movie "Bark!" which was nominated for a Grand Jury Prize at the 2002 Sundance Film Festival. She is an alum of The
Groundlings.
</item 13>

<item 14>
Cheryl Heuton
Cheryl Heuton is an American television writer and producer. Along with her husband and writing partner Nicolas Falacci, she co-created the television series
"Numb3rs" (2005). The couple created the show, a mathematics-centered departure from standard-fare Hollywood programming, to combat anti-intellectualism.
Falacci and Heuton were awarded the Carl Sagan Award for Public Understanding of Science in 2005 and, with "Numb3rs", the National Science Board′s Public
Service Award in 2007. Heuton and Falacci also co-wrote the TV movie "The Arrangement" (2013), an adaptation of Elmore Leonard’s story “When the Women Come Out
to Dance.”
</item 14>

<item 15>
McMillan & Wife
"McMillan & Wife" revolved around a 40-ish San Francisco police commissioner, Stuart McMillan (Rock Hudson) and his attractive, bright, affable wife Sally
(Susan Saint James), who was in her twenties. Often, the storylines featured Mac and Sally attending fashionable parties and charity benefits before solving
robberies and murders. John Schuck appeared as McMillan's likeable, somewhat bumbling aide Sgt. Charles Enright, and Nancy Walker played Mildred, the couple's
sarcastic, hard-drinking maid, both characters serving as comic relief.
</item 15>

<item 16>
Melbourne
Television shows are produced in Melbourne, most notably Neighbours, Kath & Kim, Winners and Losers, Offspring, Underbelly , House Husbands, Wentworth and Miss
Fisher's Murder Mysteries, along with national news-based programs such as The Project, Insiders and ABC News Breakfast. Melbourne is also known as the game
show capital of Australia; productions such as Million Dollar Minute, Millionaire Hot Seat and Family Feud are all based in Melbourne. Reality television
productions such as Dancing with the Stars, MasterChef, The Block and The Real Housewives of Melbourne are all filmed in and around Melbourne.
</item 16>

<item 17>
Celebrity Big Brother (American TV series)
Celebrity Big Brother also known as Big Brother: Celebrity Edition is a spin - off series of the American reality television series Big Brother. This season
will air during the winter of the 2017 -- 18 network television season on CBS and will be the second U.S. Big Brother season to air outside the usual summer
television season, the first being Big Brother 9 in 2008. Julie Chen will return as host, with Allison Grodner and Rich Meehan returning as executive producers.
The season will be produced by Fly on the Wall Entertainment in association with Endemol Shine North America. CBS announced that the series is set to premiere
on February 7, 2018 and conclude on February 25, 2018.
</item 17>

<item 18>
The Million Dollar Drop
The Million Dollar Drop is a game show which airs on Nine Network in Australia and is based on the UK series "The Million Pound Drop Live". However, unlike the
original UK version, it is not broadcast live, and there are several changes to the format. The show premiered on 21 March 2011 and is hosted by Eddie McGuire.
</item 18>

<item 19>
When Love Comes to Town (TV series)
When Love Comes to Town is an Australian dating reality television series that first aired on the Nine Network on 20 May 2014. The series is hosted by Natalie
Gruzlewski, who previously also hosted a similar series The Farmer Wants a Wife.
</item 19>

<item 20>
The Naked Wine Show
Sterling has blogged for and hosted "The Naked Wine Show" since 2008 and has written for the show in Canada's "National Post" newspaper about her travels to
wine destinations like France's Blois and Chaumont.
</item 20>
=== END ITEM id=b116b4bd040e1ec8 ===

=== ITEM id=59c309970178d3ef ===
Gold sentences and facts:
Sentence 0: In the late 12th-century, a school of polyphony was established at the Notre-Dame. A group of Parisian aristocrats, known as Trouvères, became known for their poetry and songs. Troubadors were also popular. During the reign of Francois I, the lute became popular in the French court, and a national musical printing house was established. During the Renaissance era, the French Boleroroyals "disported themselves in masques, ballets, allegorical dances, recitals, and opera and comedy". Baroque-era composers include Jean-Baptiste Lully, Jean-Philippe Rameau, and François Couperin and were popular. The Conservatoire de Musique de Paris was founded in 1795. By 1870, Paris had become an important centre for symphony, ballet and operatic music. Romantic-era composers (in Paris) include Hector Berlioz (La Symphonie fantastique), Charles Gounod (Faust), Camille Saint-Saëns (Samson et Delilah), Léo Delibes (Lakmé) and Jules Massenet (Thaïs), among others. Georges Bizet's Carmen premiered 3 March 1875. Carmen has since become one of the most popular and frequently-performed operas in the classical canon; Impressionist composers Claude Debussy ((La Mer) and Maurice Ravel (Boléro) also made significant contributions to piano (Clair de lune, Miroirs), orchestra, opera (Palléas et Mélisande), and other musical forms. Foreign-born composers have made their homes in Paris and have made significant contributions both with their works and their influence. They include Frédéric Chopin (Poland), Franz Liszt (Hungary), Jacques Offenbach (Germany), and Igor Stravinsky (Russia).
  Fact 0.0: In the late 12th century, a school of polyphony was established at the Notre-Dame.
  Fact 0.1: A group of Parisian aristocrats, known as Trouvères, became known for their poetry and songs.
  Fact 0.2: Troubadors were also popular.
  Fact 0.3: During the reign of Francois I, the lute became popular in the French court.
  Fact 0.4: During the reign of Francois I, a national musical printing house was established.
  Fact 0.5: During the Renaissance era, the French Boleroroyals "disported themselves in masques, ballets, allegorical dances, recitals, and opera and comedy".
  Fact 0.6: Baroque-era composers Jean-Baptiste Lully, Jean-Philippe Rameau, and François Couperin were popular.
  Fact 0.7: The Conservatoire de Musique de Paris was founded in 1795.
  Fact 0.8: By 1870, Paris had become an important centre for symphony, ballet and operatic music.
  Fact 0.9: Hector Berlioz (La Symphonie fantastique) is a Romantic-era composer in Paris.
  Fact 0.10: Charles Gounod (Faust) is a Romantic-era composer in Paris.
  Fact 0.11: Camille Saint-Saëns (Samson et Delilah) is a Romantic-era composer in Paris.
  Fact 0.12: Léo Delibes (Lakmé) is a Romantic-era composer in Paris.
  Fact 0.13: Jules Massenet (Thaïs) is a Romantic-era composer in Paris.
  Fact 0.14: Georges Bizet's Carmen premiered on 3 March 1875.
  Fact 0.15: Carmen has since become one of the most popular and frequently performed operas in the classical canon.
  Fact 0.16: Impressionist composers Claude Debussy (La Mer) and Maurice Ravel (Boléro) made significant contributions to piano (Clair de lune, Miroirs), orchestra, opera (Palléas et Mélisande), and other musical forms.
  Fact 0.17: Foreign-born composers have made their homes in Paris and made significant contributions through their works and influence.
  Fact 0.18: Foreign-born composers in Paris include Frédéric Chopin (Poland), Franz Liszt (Hungary), Jacques Offenbach (Germany), and Igor Stravinsky (Russia).
Sentence 1: Kaliningrad (Russian: Калининград, IPA: (kəljɪnjɪnˈɡrat); former German name: Königsberg; Yiddish: קעניגסבערג, Kenigsberg; Russian: Кёнигсберг, tr. Kyonigsberg; Old Prussian: Twangste, Kunnegsgarbs, Knigsberg) is the administrative center of Kaliningrad Oblast, a Russian exclave between Poland and Lithuania on the Baltic Sea.
  Fact 1.0: Kaliningrad (Russian: Калининград) is the administrative center of Kaliningrad Oblast.
  Fact 1.1: Kaliningrad was formerly known by the German name Königsberg.
  Fact 1.2: Kaliningrad's former names include the Yiddish name קעניגסבערג (Kenigsberg), the Russian name Кёнигсберг (tr. Kyonigsberg), and the Old Prussian names Twangste, Kunnegsgarbs and Knigsberg.
  Fact 1.3: Kaliningrad Oblast is a Russian exclave between Poland and Lithuania on the Baltic Sea.

Retrieved items:
<item 1>
Frédéric Chopin
Chopin's tombstone, featuring the muse of music, Euterpe, weeping over a broken lyre, was designed and sculpted by Clésinger. The expenses of the funeral and
monument, amounting to 5,000 francs, were covered by Jane Stirling, who also paid for the return of the composer's sister Ludwika to Warsaw. Ludwika took
Chopin's heart in an urn, preserved in alcohol, back to Poland in 1850.[n 9] She also took a collection of two hundred letters from Sand to Chopin; after 1851
these were returned to Sand, who seems to have destroyed them.
</item 1>

<item 2>
Frédéric Chopin
In 1836, at a party hosted by Marie d'Agoult, Chopin met the French author George Sand (born [Amantine] Aurore [Lucile] Dupin). Short (under five feet, or 152
cm), dark, big-eyed and a cigar smoker, she initially repelled Chopin, who remarked, "What an unattractive person la Sand is. Is she really a woman?" However,
by early 1837 Maria Wodzińska's mother had made it clear to Chopin in correspondence that a marriage with her daughter was unlikely to proceed. It is thought
that she was influenced by his poor health and possibly also by rumours about his associations with women such as d'Agoult and Sand. Chopin finally placed the
letters from Maria and her mother in a package on which he wrote, in Polish, "My tragedy".
</item 2>

<item 3>
Kaliningrad
Kaliningrad (Russian: Калининград, IPA: (kəljɪnjɪnˈɡrat); former German name: Königsberg; Yiddish: קעניגסבערג, Kenigsberg; Russian: Кёнигсберг, tr. Kyonigsberg;
Old Prussian: Twangste, Kunnegsgarbs, Knigsberg) is the administrative center of Kaliningrad Oblast, a Russian exclave between Poland and Lithuania on the
Baltic Sea.
</item 3>

<item 4>
Frédéric Chopin
Chopin's qualities as a pianist and composer were recognized by many of his fellow musicians. Schumann named a piece for him in his suite Carnaval, and Chopin
later dedicated his Ballade No. 2 in F major to Schumann. Elements of Chopin's music can be traced in many of Liszt's later works. Liszt later transcribed for
piano six of Chopin's Polish songs. A less fraught friendship was with Alkan, with whom he discussed elements of folk music, and who was deeply affected by
Chopin's death.
</item 4>

<item 5>
1939 German ultimatum to Lithuania
Klaipėda (German: Memel), an important seaport in East Prussia, was detached from Germany by Article 28 of the Treaty of Versailles and was governed by the
Allies according to Article 99. France assumed administration of the region while Lithuania continued to lobby for its control, claiming that it should belong
to Lithuania as it had a significant Lithuanian population (see Lithuania Minor) and was that country's only access to the Baltic Sea. Poland also laid claim to
the territory. As the Allies were hesitant to make a decision and it seemed that the region would remain a free state much like the Free City of Danzig,
Lithuania took the initiative and organized the Klaipėda Revolt in January 1923. Soviet Russia and Germany supported the action. The region, as an autonomous
territory with its own parliament (Klaipėda Parliament), was attached to Lithuania. The region covered about 2,400 km² and had a population of approximately
140,000.During the 1920s, Lithuania and Germany maintained a relatively normal relationship as they were united by anti-Polish sentiment.
</item 5>

<item 6>
Frédéric Chopin
Sand, in a letter to Grzymała of June 1838, admitted strong feelings for the composer and debated whether to abandon a current affair in order to begin a
relationship with Chopin; she asked Grzymała to assess Chopin's relationship with Maria Wodzińska, without realising that the affair, at least from Maria's
side, was over.
</item 6>

<item 7>
Frédéric Chopin
In September 1828 Chopin, while still a student, visited Berlin with a family friend, zoologist Feliks Jarocki, enjoying operas directed by Gaspare Spontini and
attending concerts by Carl Friedrich Zelter, Felix Mendelssohn and other celebrities. On an 1829 return trip to Berlin, he was a guest of Prince Antoni
Radziwiłł, governor of the Grand Duchy of Posen—himself an accomplished composer and aspiring cellist. For the prince and his pianist daughter Wanda, he
composed his Introduction and Polonaise brillante in C major for cello and piano, Op. 3.
</item 7>

<item 8>
Frédéric Chopin
Chopin's output as a composer throughout this period declined in quantity year by year. Whereas in 1841 he had written a dozen works, only six were written in
1842 and six shorter pieces in 1843. In 1844 he wrote only the Op. 58 sonata. 1845 saw the completion of three mazurkas (Op. 59). Although these works were more
refined than many of his earlier compositions, Zamoyski opines that "his powers of concentration were failing and his inspiration was beset by anguish, both
emotional and intellectual."
</item 8>

<item 9>
Frédéric Chopin
Chopin's music remains very popular and is regularly performed, recorded and broadcast worldwide. The world's oldest monographic music competition, the
International Chopin Piano Competition, founded in 1927, is held every five years in Warsaw. The Fryderyk Chopin Institute of Poland lists on its website over
eighty societies world-wide devoted to the composer and his music. The Institute site also lists nearly 1,500 performances of Chopin works on YouTube as of
January 2014.
</item 9>

<item 10>
Frédéric Chopin
At the funeral of the tenor Adolphe Nourrit in Paris in 1839, Chopin made a rare appearance at the organ, playing a transcription of Franz Schubert's lied Die
Gestirne. On 26 July 1840 Chopin and Sand were present at the dress rehearsal of Berlioz's Grande symphonie funèbre et triomphale, composed to commemorate the
tenth anniversary of the July Revolution. Chopin was reportedly unimpressed with the composition.
</item 10>
=== END ITEM id=59c309970178d3ef ===
