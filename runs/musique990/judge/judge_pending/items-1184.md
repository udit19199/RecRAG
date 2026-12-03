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

=== ITEM id=c58b26aef84c26ec ===
Gold sentences and facts:
Sentence 0: A Lưới is a rural district of Thừa Thiên-Huế Province in the North Central Coast region of Vietnam. It is located west in the highly mountainous area of A Shau Valley bordering Laos. The population includes many Bru, Hoa and Tà Ôi people. As of 2003 the district had a population of 38,616. The district covers an area of 1,229 km² and its capital lies at A Lưới, a former French airfield, later used by the Americans in Operation Delaware and then by the North Vietnamese for courier flights.
  Fact 0.0: A Lưới is a rural district of Thừa Thiên-Huế Province.
  Fact 0.1: A Lưới is in the North Central Coast region of Vietnam.
  Fact 0.2: A Lưới is located west in the highly mountainous area of A Shau Valley.
  Fact 0.3: A Lưới borders Laos.
  Fact 0.4: The population of A Lưới includes many Bru, Hoa and Tà Ôi people.
  Fact 0.5: As of 2003, the A Lưới district had a population of 38,616.
  Fact 0.6: The A Lưới district covers an area of 1,229 km².
  Fact 0.7: The capital of the A Lưới district is at A Lưới.
  Fact 0.8: A Lưới, the capital, is a former French airfield.
  Fact 0.9: The A Lưới airfield was later used by the Americans in Operation Delaware.
  Fact 0.10: The A Lưới airfield was then used by the North Vietnamese for courier flights.
Sentence 1: Bon "John" Phan (born October 10, 1974 in Da Nang, Vietnam) is a Vietnamese-American professional poker player based in Stockton, California who is a two time World Series of Poker bracelet winner and is a winner and four time final tablist of World Poker Tour Championships.
  Fact 1.0: Bon 'John' Phan was born October 10, 1974 in Da Nang, Vietnam.
  Fact 1.1: Bon 'John' Phan is a Vietnamese-American professional poker player.
  Fact 1.2: Bon 'John' Phan is based in Stockton, California.
  Fact 1.3: Bon 'John' Phan is a two-time World Series of Poker bracelet winner.
  Fact 1.4: Bon 'John' Phan is a winner of the World Poker Tour Championships.
  Fact 1.5: Bon 'John' Phan is a four-time final tablist of the World Poker Tour Championships.
Sentence 2: South Central Coast (Vietnamese: Duyên hải Nam Trung Bộ) is one of the regions of Vietnam. It consists of the independent municipality of Đà Nẵng and seven other provinces. The two southern provinces Ninh Thuận and Bình Thuận are sometimes seen as part of the Southeast region.The Paracel Islands (Hoàng Sa District), and Spratly Islands (Trường Sa District), are also part of this region.
  Fact 2.0: South Central Coast (Vietnamese: Duyên hải Nam Trung Bộ) is one of the regions of Vietnam.
  Fact 2.1: South Central Coast consists of the independent municipality of Đà Nẵng and seven other provinces.
  Fact 2.2: The provinces Ninh Thuận and Bình Thuận are sometimes seen as part of the Southeast region.
  Fact 2.3: Ninh Thuận and Bình Thuận are the two southern provinces of South Central Coast.
  Fact 2.4: The Paracel Islands (Hoàng Sa District) are also part of the South Central Coast region.
  Fact 2.5: The Spratly Islands (Trường Sa District) are also part of the South Central Coast region.

Retrieved items:
<item 1>
Phú Lương (mountain)
Phu Luong is a mountain in Vietnam. It has an elevation of above sea level. With a topographic prominence of it is the fourth most prominent peak in Indochina
(comprising Vietnam, Laos, and Cambodia). Phu Luong is located within the Sơn La Province of Vietnam.
</item 1>

<item 2>
South Central Coast
South Central Coast (Vietnamese: Duyên hải Nam Trung Bộ) is one of the regions of Vietnam. It consists of the independent municipality of Đà Nẵng and seven
other provinces. The two southern provinces Ninh Thuận and Bình Thuận are sometimes seen as part of the Southeast region.The Paracel Islands (Hoàng Sa
District), and Spratly Islands (Trường Sa District), are also part of this region.
</item 2>

<item 3>
A Lim
A Lim is a village in south-eastern Laos near the border with Vietnam. It is located in Kaleum District in Sekong Province.
</item 3>

<item 4>
Piang Luang
Piang Luang () is a "tambon" (subdistrict) of Wiang Haeng District, in Chiang Mai Province, Thailand. In 2005 it had a total population of 16,757 people. The
"tambon" contains 9 villages. The town lies near the border with Shan State, Burma.
</item 4>

<item 5>
Laotian diaspora
The Laotian diaspora consists of roughly 800,000 (2.5 million estimated 2018 by Seangdao Somsy LHK LLX) people, both descendants of early emigrants from Laos,
as well as more recent refugees who escaped the country following its communist takeover as a result of the Laotian Civil War. The overwhelming majority of
overseas Laotians live in just three countries: Thailand, the United States, and France.
</item 5>

<item 6>
Nahe mine
The Nahe mine is a large potash mine located in southern Laos in Khammouane Province. Nahe represents one of the largest potash reserves in Laos having
estimated reserves of 226 million tonnes of ore grading 17.5% potassium chloride.
</item 6>

<item 7>
A Don
A Don is a village in south-eastern Laos near the border with Vietnam. It is located in Kaleum District in Sekong Province.
</item 7>

<item 8>
Khong Island
Khong Island or Don Khong is the largest island and the seat of administration in the Si Phan Don riverine archipelago located in the Mekong River, Khong
District, Champasak Province, southern Laos.
</item 8>

<item 9>
A Lưới District
A Lưới is a rural district of Thừa Thiên-Huế Province in the North Central Coast region of Vietnam. It is located west in the highly mountainous area of A Shau
Valley bordering Laos. The population includes many Bru, Hoa and Tà Ôi people. As of 2003 the district had a population of 38,616. The district covers an area
of 1,229 km² and its capital lies at A Lưới, a former French airfield, later used by the Americans in Operation Delaware and then by the North Vietnamese for
courier flights.
</item 9>

<item 10>
Na Khaulom
Na Khaulom or Ban Na Khaulom is a village in Bolikhamsai Province, in western Laos. It lies in Paksan District, to the east by road from Nong Boua and Paksan
near the border with Thailand.Na Khaulom is the eastern point of the road leading out of Paksan. At Na Khaulom the road splits north-south. The small town of
Borikham lies to the north.
</item 10>

<item 11>
Ban Hinlat
Ban Hinlat is a fishing village in Mounlapamok District, Champasak Province, in southern Laos. It is located near the border with Cambodia.
</item 11>

<item 12>
A Magne
A Magne is a village in south-eastern Laos near the border with Vietnam. It is located in Sa Mouay District in Saravane Province.
</item 12>

<item 13>
Thới Bình District
Thới Bình is a rural district of Cà Mau Province in the Mekong Delta region of Vietnam. As of 2003 the district had a population of 138,763. The district covers
an area of 631 km². The district capital lies at Thới Bình. Thới Bình borders U Minh District to the west, Kiên Giang Province to the north, Bạc Liêu Province
to the east and northeast, and Cà Mau to the south.
</item 13>

<item 14>
Papa John's Pizza
The Papa John's restaurant was founded in 1984 when ``Papa ''John Schnatter knocked out a broom closet in the back of his father's tavern, Mick's Lounge, in
Jeffersonville, Indiana. He then sold his 1971 Camaro Z28 to purchase US $1,600 worth of used pizza equipment and began selling pizzas to the tavern's customers
out of the converted closet. His pizzas proved sufficiently popular that a year later he moved into an adjoining space. Dipping sauce specifically for pizza was
invented by Papa John's Pizza that same year, and has since become popular when eating pizza, especially the crust. The company went public in 1993. A year
later it had 500 stores, and by 1997 it had opened 1,500 stores. In 2009, Schnatter reacquired the Camaro back after offering a reward of $250,000 for the car.
</item 14>

<item 15>
Khong District, Laos
Khong is a district ("muang") of Champassack Province in southwestern Laos. The district borders Cambodia in the far south and is famous for the Khonephapheng
Waterfalls and the Si Phan Don (4000 Islands) area.
</item 15>

<item 16>
Ban Pakpo
Ban Pakpo, also Pak Pok or Pakpo, is a village in Vientiane Province, Laos. It is located north along Route 13 from Vang Vieng, not far from the eastern bank of
the Nam Song River. To the northwest of the village is the Tham Pha Thao cave and the Tham Sang Triangle of four caves.
</item 16>

<item 17>
Kon Tum Province
Kon Tum Province lies in the Central Highlands region of Vietnam and shares borders with Laos and Cambodia. It has an area of 9,934 square km and a population
of approximately 530,000. The economy is primarily agricultural.
</item 17>

<item 18>
Phommathat
Phommathat was the fourth king of Lan Xang (Laos) (ruled 1428–1429). He was Lan Kham Deng's oldest son. He was king for only 10 months. He was assassinated by
Nang Keo Phimpha. He was succeeded by Yukhon.
</item 18>

<item 19>
John Phan
Bon "John" Phan (born October 10, 1974 in Da Nang, Vietnam) is a Vietnamese-American professional poker player based in Stockton, California who is a two time
World Series of Poker bracelet winner and is a winner and four time final tablist of World Poker Tour Championships.
</item 19>

<item 20>
Nông Văn Vân
Nông Văn Vân (農文雲, ?–1835) was the leader of a peasant revolt in Vietnam from 1833-1835. Although the revolt is often seen as Nùng tribal separatism, historian
Nguyễn Phan Quang argues that the revolt had national aspirations.
</item 20>

<item 21>
Ban Nampo
Ban Nampo is a village in Vientiane Province, Laos. It is located north along Route 13 from Vang Vieng, not far from the eastern bank of the Nam Song River. The
Nam Po River flows into the Nam Song to the south. To the north is the village of Pak Pok.
</item 21>

<item 22>
Phan Huy Quát
Phan Huy Quát (Hà Tĩnh Province, 12 June 1908 – 27 April 1979) served as acting Prime Minister of the State of Vietnam and also as Prime Minister of the
Republic of Vietnam.
</item 22>

<item 23>
Viengthong District, Houaphanh
Viengthong is a district ("muang") of Houaphanh Province in northeastern Laos. It is the gateway to the Nam Et-Phou Louey National Protected Area (NPA), which
is home to a number of endangered species including tigers. The park headquarters are in the town.
</item 23>

<item 24>
Joe Ah Chan
Joe Ah Chan ("Chan Hock Joe") (1882–14 December 1959) was a New Zealand greengrocer, horticulturist and wine-maker. He was born in Guangdong Province, China on
1882.
</item 24>

<item 25>
That Dam
That Dam (Lao ທາດດຳ, meaning Black Stupa) is a large stupa located in Vientiane, Laos. Many Laotians believe it is inhabited by a seven-headed nāga who tried to
protect them from an invasion by the Siamese army in 1827.
</item 25>

<item 26>
Muang Kham, Chiang Rai
Muang Kham () is a village and "tambon" (subdistrict) of Phan District, in Chiang Rai Province, Thailand. In 2005 it had a total population of 8837 people. The
"tambon" contains 17 villages.
</item 26>

<item 27>
Mueang Phan
Mueang Phan () is a village and "tambon" (subdistrict) of Phan District, in Chiang Rai Province, Thailand. In 2005 it had a total population of 19,326 people.
The "tambon" contains 25 villages.
</item 27>

<item 28>
Ban Pha Tang
Ban Pha Tang or Ban Phatang is a small town in Vientiane Province, Laos. It is located north along Route 13 from Vang Vieng, north of Ban Pakpo, on the bank of
the Nam Song River. From Ban Pha Tang, the road climbs steeply to Ban Phahom, Ban Thieng and Muang Kasi. Lonely Planet describes it as a "pretty riverside
village named after Pha Tang, a towering limestone cliff. The town's bridge offers a very photogenic view of its namesake." Phatang Resort lies to the south of
the settlement.
</item 28>

<item 29>
Lung Leng
Lung Leng is an archaeological site located in Sa Binh commune, Sa Thầy District, Kon Tum Province of the Central Highlands region of Vietnam.
</item 29>

<item 30>
Nam Theun
Nam Theun, also known as Khading, is a river in Laos, in Khammouane and Bolikhamsai Provinces. Together with its tributaries Nam One, Nam Noy, and Nam Theun it
has total length of and drains an area of . "Nam Theun" is also three options for large dams on the same river, called Nam Theun 1, Nam Theun 1-2 and Nam Theun
2. Nam Theun 2, which was considered the most economic of the three options, is in operation.
</item 30>

<item 31>
Leaders of the Vietnam War
He left his country on a French steamer in 1911 and traveled extensively around the world participating actively in the Communist International before returning
to Vietnam in 1941. He then organized and led the Viet Minh to fight for Vietnamese Independence. He became more popular for his declaration of Vietnam
independence from France, which paraphrased a part of the U.S declaration of independence that says ``All men are created equal... ''Since 1945, he became a
prime minister and president of the Democratic Republic of Vietnam (North Vietnam). In the late 1950s, Ho Chi Minh organized another communist guerrilla
movement widely known as Viet Cong in South Vietnam.
</item 31>

<item 32>
Xe Kaman River
The Xe Kaman is a river of southeastern Laos. It flows through the Dong Ampham National Biodiversity Conservation Area of Attapeu Province. The river is known
to have populations of dolphins. The area is being destroyed by a dam being built on the river. The village of Ban Hin Dam lies on the river and is where boat
trips are launched.
</item 32>

<item 33>
Mount Cẩn
núi Cẩn is a mountain of the Xuân Sơn National Park in Phú Thọ Province in northern Vietnam. It is the third highest point in the park at 1144 metres. The Park
also contains núi Voi and núi Ten.
</item 33>

<item 34>
Pakxan
Paksane, Paksan or Muang Pakxan (Lao ປາກຊັນ) () is a town in Bolikhamsai Province, in western Laos. It is the capital of Paksan District. The Nam Xan River
joins the Mekong River at Paksan on the border with Thailand, opposite Bung Kan. Paksan is well connected to the south of Laos by Route 13.
</item 34>

<item 35>
History of Vietnam
In 207 BC, Qin warlord Triệu Đà (pinyin: Zhao Tuo) established his own independent kingdom in present - day Guangdong / Guangxi area. He proclaimed his new
kingdom as Nam Việt (pinyin: Nanyue), starting the Triệu dynasty. Triệu Đà later appointed himself a commandant of central Guangdong, closing the borders and
conquering neighboring districts and titled himself ``King of Nam Viet ''In 179 BC, he defeated King An Dương Vương and annexed Âu Lạc.
</item 35>

<item 36>
Lâm Thao District
Lâm Thao is a rural district of Phú Thọ Province in the Northeast region of Vietnam. As of 2003 the district had a population of 106,610. The district covers an
area of 115 km². The district capital lies at Lâm Thao.
</item 36>

<item 37>
Lâm Đồng Province
Lâm Đồng () is a province located in the Central Highlands () region of Vietnam. Its capital is Da Lat. Lâm Đồng borders Khánh Hòa Province and Ninh Thuận
Province to the east, Đồng Nai Province to the southwest, Bình Thuận Province to the southeast, Đắk Lắk Province to the north, and Đắk Nông Province to the
northwest. It is the only Central Highlands province which does not share its western border with Cambodia.
</item 37>

<item 38>
An Phú District
An Phú is a district of An Giang Province in the Mekong Delta region of Vietnam on the border with Cambodia. An Phú juts out at the western edge of Vietnam into
Cambodia. As of 2003 the district had a population of 178,613. The district covers an area of 226 km². The district capital lies at An Phú town.
</item 38>

<item 39>
Sa Thầy District
Sa Thầy is a rural district of Kon Tum Province in the Central Highlands region of Vietnam. This is a very mountainous district, with many hydro electric dam
projects located along the major rivers. The district has one of the lowest population densities in Vietnam. As of 2003 the district had a population of 29,605.
The district covers an area of 2,412 km². The district capital lies at Sa Thầy.
</item 39>

<item 40>
Nam Khan
Nam Khan is a river in Laos. It flows through Luang Prabang. It is a major tributary of the river Mekong, with which it joins at Luang Prabang.
</item 40>

<item 41>
A Doi
A Doi is a village in south-eastern Laos near the border with Vietnam. It is located in Kaleum District in Sekong Province.
</item 41>

<item 42>
Route 3 (Laos)
Route 3 is an important link in the north of Laos between China and Thailand. The 197 km route begins in the provincial capital Luang Namtha, Louang Namtha
Province, Laos. It runs southwestwards reaching the provincial capital of Ban Houayxay, Bokeo Province, on river Mekong. On completion of the Fourth Thai-Lao
Friendship Bridge it will end there. China is interested in improving traffic routes to Southeast Asia, to be financed with together with Thailand. China has
the main share in the expansion of highways in Laos. The Laotian section is part of the Kunming–Bangkok Expressway, which is part of the Asian Highway AH3.
</item 42>

<item 43>
Ho Chi Minh trail
Hồ Chí Minh Trail Southeastern Laos Ho Chi Minh Trail, 1967 Type Logistical system Site information Controlled by National Liberation Front Site history Built
1959 -- 1975 In use 1959 -- 1975 Battles / wars Operation Barrel Roll Operation Steel Tiger Operation Tiger Hound Operation Commando Hunt Cambodian Incursion
Operation Lam Son 719 Ho Chi Minh Campaign Operation Left Jab Operation Honorable Dragon Operation Diamond Arrow Project Copper Operation Phiboonpol Operation
Sayasila Operation Bedrock Operation Thao La Operation Black Lion Garrison information Past commanders Võ Bẩm Phan Trọng Tuệ Đồng Sỹ Nguyên Hoàng Thế Thiện
Garrison 5,000 -- 60,000
</item 43>

<item 44>
Northeast (Vietnam)
The northern part junction with Vietnam-China border are the plateau (highland) turns from west to east are: Bắc Hà, Quản Bạ, Đồng Văn. Two first plateau has an
average elevation of 1000-1200m. Đồng Văn Plateau is 1600m. River and stream flowing through the plateau created a long and deep canyons. There are also some
small plain, which is Thất Khê, Lạng Sơn, Lộc Bình, Cao Bằng.
</item 44>

<item 45>
Cả River
The Cả River (Laotian: Nam Khan, Vietnamese: Sông Cả or better known as sông Lam or Lam River wikt:蓝) is a river in mainland Southeast Asia. It originates in
the Loi Mountains of Laos, crossing Laos's Xiangkhouang Province, Vietnam's Nghệ An and Hà Tĩnh provinces and empties into the Gulf of Tonkin, on the North
Central Coast of Vietnam, after a 512 km journey. The Cả River zone is classified as 300 km by the Vietnam Geographical Survey. The Bến Thủy bridge, crossing
into Bến Thủy, Vinh, crosses the Cả River on its Cửa Hội estuary.
</item 45>

<item 46>
Ban Kenpha
Ban Kenpha is a village in Houaphanh Province, northeastern Laos. It is to the northeast of Vieng Kham, not far from Muang Xon.
</item 46>

<item 47>
Tham Non
Tham Non is a cave to the north of Vang Vieng, Laos. It is located in close proximity to the Nam Song River.
</item 47>

<item 48>
Phù Yên District
Phú Yên is a rural district of Sơn La Province in the Northwest region of Vietnam. As of 2003, the district had a population of 103,459. The district covers an
area of 1,227 km². The district capital lies at Phú Yên.
</item 48>

<item 49>
Cái River
The Cái River () is a river of Vietnam. It flows through Khánh Hòa Province and Đắk Lắk Province. The river has a basin area of 1904 km².
</item 49>

<item 50>
Quán Sứ Temple
Quán Sứ Temple (, is a Buddhist temple located at 73 Quan Su Street, Hanoi, Vietnam. The temple is the headquarters of the Buddhist Sangha of Vietnam.
</item 50>
=== END ITEM id=c58b26aef84c26ec ===

=== ITEM id=a0a4213c6a0919c4 ===
Gold sentences and facts:
Sentence 0: Despite Martin Luther's harsh polemics against his Roman Catholic opponents over issues concerning Mary and the saints, theologians appear to agree that Luther adhered to the Marian decrees of the ecumenical councils and dogmas of the church. He held fast to the belief that Mary was a perpetual virgin and the Theotokos or Mother of God. Special attention is given to the assertion that Luther, some three-hundred years before the dogmatization of the Immaculate Conception by Pope Pius IX in 1854, was a firm adherent of that view. Others maintain that Luther in later years changed his position on the Immaculate Conception, which, at that time was undefined in the Church, maintaining however the sinlessness of Mary throughout her life. For Luther, early in his life, the Assumption of Mary was an understood fact, although he later stated that the Bible did not say anything about it and stopped celebrating its feast. Important to him was the belief that Mary and the saints do live on after death. "Throughout his career as a priest-professor-reformer, Luther preached, taught, and argued about the veneration of Mary with a verbosity that ranged from childlike piety to sophisticated polemics. His views are intimately linked to his Christocentric theology and its consequences for liturgy and piety." Luther, while revering Mary, came to criticize the "Papists" for blurring the line, between high admiration of the grace of God wherever it is seen in a human being, and religious service given to another creature. He considered the Roman Catholic practice of celebrating saints' days and making intercessory requests addressed especially to Mary and other departed saints to be idolatry. His final thoughts on Marian devotion and veneration are preserved in a sermon preached at Wittenberg only a month before his death:
  Fact 0.0: Martin Luther was harsh in his polemics against his Roman Catholic opponents over issues concerning Mary and the saints.
  Fact 0.1: Theologians appear to agree that Luther adhered to the Marian decrees of the ecumenical councils.
  Fact 0.2: Theologians appear to agree that Luther adhered to the dogmas of the church.
  Fact 0.3: Luther held fast to the belief that Mary was a perpetual virgin.
  Fact 0.4: Luther held fast to the belief that Mary was the Theotokos, or Mother of God.
  Fact 0.5: Special attention is given to the assertion that Luther, some three hundred years before the dogmatization of the Immaculate Conception by Pope Pius IX in 1854, was a firm adherent of that view.
  Fact 0.6: Pope Pius IX dogmatized the Immaculate Conception in 1854.
  Fact 0.7: Others maintain that Luther in later years changed his position on the Immaculate Conception.
  Fact 0.8: At that time, the Immaculate Conception was undefined in the Church.
  Fact 0.9: Others maintain that Luther maintained the sinlessness of Mary throughout her life.
  Fact 0.10: For Luther, early in his life, the Assumption of Mary was an understood fact.
  Fact 0.11: Luther later stated that the Bible did not say anything about the Assumption of Mary.
  Fact 0.12: Luther later stopped celebrating the feast of the Assumption.
  Fact 0.13: Important to Luther was the belief that Mary and the saints do live on after death.
  Fact 0.14: Throughout his career as a priest-professor-reformer, Luther preached, taught, and argued about the veneration of Mary with a verbosity that ranged from childlike piety to sophisticated polemics.
  Fact 0.15: Luther's views on Mary are intimately linked to his Christocentric theology.
  Fact 0.16: Luther's views on Mary are linked to the consequences of his Christocentric theology for liturgy and piety.
  Fact 0.17: Luther, while revering Mary, came to criticize the 'Papists' for blurring the line between high admiration of the grace of God wherever it is seen in a human being, and religious service given to another creature.
  Fact 0.18: Luther considered the Roman Catholic practice of celebrating saints' days to be idolatry.
  Fact 0.19: Luther considered the Roman Catholic practice of making intercessory requests addressed especially to Mary and other departed saints to be idolatry.
  Fact 0.20: Luther's final thoughts on Marian devotion and veneration are preserved in a sermon.
  Fact 0.21: The sermon was preached at Wittenberg only a month before Luther's death.
Sentence 1: Medardo Joseph Mazombwe (24 September 1931 – 29 August 2013) was a Cardinal of the Catholic Church. He was the former Archbishop of the Roman Catholic Archdiocese of Lusaka (1996–2006) and Bishop of the Roman Catholic Diocese of Chipata (1970–1996).
  Fact 1.0: Medardo Joseph Mazombwe was born on 24 September 1931.
  Fact 1.1: Medardo Joseph Mazombwe died on 29 August 2013.
  Fact 1.2: Medardo Joseph Mazombwe was a Cardinal of the Catholic Church.
  Fact 1.3: Medardo Joseph Mazombwe was the former Archbishop of the Roman Catholic Archdiocese of Lusaka (1996–2006).
  Fact 1.4: Medardo Joseph Mazombwe was Bishop of the Roman Catholic Diocese of Chipata (1970–1996).
Sentence 2: Although there had been significant earlier attempts to reform the Catholic Church before Luther -- such as those of Jan Hus, Peter Waldo, and John Wycliffe -- Martin Luther is widely acknowledged to have started the Reformation with the Ninety - five Theses. Luther began by criticising the sale of indulgences, insisting that the Pope had no authority over purgatory and that the Catholic doctrine of the merits of the saints had no foundation in the Bible. The Protestant Reformation, however, would come to incorporate doctrinal changes such as a complete reliance on Scripture as a source of proper belief (sola scriptura) and the belief that faith in Jesus, and not good works, is the only way to obtain God's pardon for sin (sola fide). The core motivation behind these changes was theological, though many other factors played a part, including the rise of nationalism, the Western Schism that eroded loyalty to the Papacy, the perceived corruption of the Roman Curia, the impact of humanism, and the new learning of the Renaissance that questioned much traditional thought.
  Fact 2.0: There were significant earlier attempts to reform the Catholic Church before Luther, such as those of Jan Hus, Peter Waldo, and John Wycliffe.
  Fact 2.1: Martin Luther is widely acknowledged to have started the Reformation with the Ninety-five Theses.
  Fact 2.2: Luther began by criticising the sale of indulgences.
  Fact 2.3: Luther insisted that the Pope had no authority over purgatory.
  Fact 2.4: Luther insisted that the Catholic doctrine of the merits of the saints had no foundation in the Bible.
  Fact 2.5: The Protestant Reformation would come to incorporate doctrinal changes such as complete reliance on Scripture as a source of proper belief (sola scriptura).
  Fact 2.6: The Protestant Reformation would come to incorporate the belief that faith in Jesus, and not good works, is the only way to obtain God's pardon for sin (sola fide).
  Fact 2.7: The core motivation behind these changes was theological.
  Fact 2.8: Many other factors played a part in these changes.
  Fact 2.9: Other factors included the rise of nationalism.
  Fact 2.10: Other factors included the Western Schism that eroded loyalty to the Papacy.
  Fact 2.11: Other factors included the perceived corruption of the Roman Curia.
  Fact 2.12: Other factors included the impact of humanism.
  Fact 2.13: Other factors included the new learning of the Renaissance that questioned much traditional thought.
Sentence 3: Wittenberg is a district () in the east of Saxony-Anhalt, Germany. Neighboring districts are (from west clockwise) Anhalt-Bitterfeld, the district-free city of Dessau-Roßlau, the districts of Potsdam-Mittelmark, Teltow-Fläming and Elbe-Elster in Brandenburg, and the district of Nordsachsen in the Free State of Saxony.
  Fact 3.0: Wittenberg is a district in the east of Saxony-Anhalt, Germany.
  Fact 3.1: The neighboring districts of Wittenberg are, from west clockwise, Anhalt-Bitterfeld.
  Fact 3.2: Dessau-Roßlau is a district-free city neighboring Wittenberg.
  Fact 3.3: Potsdam-Mittelmark is a neighboring district of Wittenberg.
  Fact 3.4: Teltow-Fläming is a neighboring district of Wittenberg.
  Fact 3.5: Elbe-Elster in Brandenburg is a neighboring district of Wittenberg.
  Fact 3.6: Nordsachsen in the Free State of Saxony is a neighboring district of Wittenberg.

Retrieved items:
<item 1>
Martyrs' Shrine
The Martyrs' Shrine is a Roman Catholic church in Midland, Ontario, Canada, which is consecrated to the memory of the Canadian Martyrs, six Jesuit Martyrs and
two lay persons from the mission of Sainte-Marie among the Hurons. It is one of nine national shrines in Canada, including, among others, St. Joseph's Oratory
in Montreal and the Basilica of Sainte-Anne-de-Beaupré.
</item 1>

<item 2>
Ambroise-Marie Carré
Both before and after the war, he preached many sermons and participated in conferences in France and abroad (especially in the Netherlands, Switzerland, Italy,
and Belgium). He preached the Lenten sermons many times at Notre Dame de Paris, and in 1964, Paul VI called him to present spiritual exercises at the Vatican.
He was elected to the Académie française on 26 June 1975, replacing Jean Cardinal Daniélou, a post he held until his death on 15 January 2004 at Ancourt, in
France.
</item 2>

<item 3>
Iglesia Maradoniana
The Iglesia Maradoniana (; literally "Maradonian Church") is a religion, created by fans of the retired Argentine football player Diego Maradona, whom they
believe to be the best player of all time.
</item 3>

<item 4>
Pope Paul VI
Upon his election to the papacy, Montini took the pontifical name Paul VI (the first to take the name "Paul" since 1605) to indicate a renewed worldwide mission
to spread the message of Christ, following the example of Apostle St. Paul.[citation needed] He re-convened the Second Vatican Council, which was automatically
closed with the death of John XXIII, and gave it priority and direction. After the council had concluded its work, Paul VI took charge of the interpretation and
implementation of its mandates, often walking a thin line between the conflicting expectations of various groups within Catholicism. The magnitude and depth of
the reforms affecting all fields of Church life during his pontificate exceeded similar reform policies of his predecessors and successors. Paul VI was a Marian
devotee, speaking repeatedly to Marian congresses and mariological meetings, visiting Marian shrines and issuing three Marian encyclicals. Following his famous
predecessor Saint Ambrose of Milan, he named Mary as the Mother of the Church during the Second Vatican Council. Paul VI sought dialogue with the world, with
other Christians, other religions, and atheists, excluding nobody.
</item 4>

<item 5>
Catholic Church in Lesotho
Many Christians still practice their traditional cultural beliefs and rituals along with Christianity. The Catholic Church has fused some aspects of local
culture into its services. For example, the singing of hymns during services has developed into a local and traditional way of singing (a repetitive call and
response style) in Sesotho, the indigenous language, as well as English. In addition priests are seen dressed in local dress during services.
</item 5>

<item 6>
Marira
Marira is a village in the rural areas of Shurugwi, Midlands Province, Zimbabwe, 25 km southeast of Shurugwi along the main road to Masvingo, Beit Bridge from
Gweru thereby linking it with main cities of Zimbabwe and other neighbouring countries in the region notably South Africa and Botswana. Of all the rural areas
in Shurugwi, this has been strategically located. The first people to stay here were settled by the white settlers from the British South Africa Company who
were coming from South Africa commonly known in the local language as "Majoni" after they were forcibly removed from their lands during the 19th century.
"Mujoni" was someone from Johannesburg which locally is shortened 'Joni' just like 'muzulu' for a Zulu speaking person, " for someone from Zambia etc. "Majoni"
when they are many.
</item 6>

<item 7>
Zhejiang
The rapid development of religions in Zhejiang has driven the local committee of ethnic and religious affairs to enact measures to rationalise them in 2014,
variously named "Three Rectifications and One Demolition" operations or "Special Treatment Work on Illegally Constructed Sites of Religious and Folk Religion
Activities" according to the locality. These regulations have led to cases of demolition of churches and folk religion temples, or the removal of crosses from
churches' roofs and spires. An exemplary case was that of the Sanjiang Church.
</item 7>

<item 8>
Joseph De Piro
Giuseppe De Piro or Joseph De Piro, (2 November 1877 – 17 September 1933) was a Roman Catholic priest and missionary. He founded The Missionary Society of St
Paul (MSSP) in June 1910 with a charism that Maltese priests would become missionaries. Presently holding the status of Servant of God, he is a candidate for
beatification.
</item 8>

<item 9>
Victor Razafimahatratra
Victor Razafimahatratra was born in Ambanitsilena-Ranomasina, and studied at the Major Seminary of Fianarantsoa before entering the Society of Jesus, more
commonly known as the Jesuits, on 19 September 1945. He continued his education at the Jesuit schools in Fianarantsoa, and then went to Belgium to study at the
Theological Faculty of Brussels and the Catechetical Center "Lumen Gentium", also in Brussels.
</item 9>

<item 10>
Morrumbene District
Morrumbene District is a district of Inhambane Province in south-east Mozambique. Its principal town is Morrumbene. The district is located at the east of the
province and borders with Massinga District in the north, Homoine District in the south, and with Funhalouro District in the west. In the east, the district is
bounded by the Indian Ocean. The area of the district is . In terms of the area, this is the biggest district of Inhambane Province. It has a population of
124,471 .
</item 10>

<item 11>
Mary, mother of Jesus
Despite Martin Luther's harsh polemics against his Roman Catholic opponents over issues concerning Mary and the saints, theologians appear to agree that Luther
adhered to the Marian decrees of the ecumenical councils and dogmas of the church. He held fast to the belief that Mary was a perpetual virgin and the Theotokos
or Mother of God. Special attention is given to the assertion that Luther, some three-hundred years before the dogmatization of the Immaculate Conception by
Pope Pius IX in 1854, was a firm adherent of that view. Others maintain that Luther in later years changed his position on the Immaculate Conception, which, at
that time was undefined in the Church, maintaining however the sinlessness of Mary throughout her life. For Luther, early in his life, the Assumption of Mary
was an understood fact, although he later stated that the Bible did not say anything about it and stopped celebrating its feast. Important to him was the belief
that Mary and the saints do live on after death.
</item 11>

<item 12>
Mzingwane River
The Mzingwane River, formerly known Umzingwane River as or Umzingwani River is a major left-bank tributary of the Limpopo River in Zimbabwe. It rises near Fort
Usher, Matobo District, south of Bulawayo and flows into the Limpopo River near Beitbridge, downstream of the mouth of the Shashe River and upstream of the
mouth of the Bubye River.
</item 12>

<item 13>
Anthony Maria Zaccaria
Saint Anthony Maria Zaccaria (Italian: Antonio Maria Zaccaria) (1502 – 5 July 1539) was an early leader of the Counter Reformation, the founder of religious
orders (Barnabites) and a promoter of the devotion to the Passion of Christ, the Eucharist and the renewal of the religious life among the lay people. His feast
day is celebrated on 5 July.
</item 13>

<item 14>
Mission Nuestra Señora de la Soledad
Mission Nuestra Señora de la Soledad, known colloquially as the Soledad Mission or Mission Soledad, is a Spanish mission located near the present - day town of
Soledad, California. The mission was founded by the Franciscan order on October 9, 1791 to convert the Native Americans living in the area to Catholicism. It
was the thirteenth of California's Spanish missions, and is named for Mary, Our Lady of Solitude. The town of Soledad is named for the mission.
</item 14>

<item 15>
Mary, mother of Jesus
Important to him was the belief that Mary and the saints do live on after death. "Throughout his career as a priest-professor-reformer, Luther preached, taught,
and argued about the veneration of Mary with a verbosity that ranged from childlike piety to sophisticated polemics. His views are intimately linked to his
Christocentric theology and its consequences for liturgy and piety." Luther, while revering Mary, came to criticize the "Papists" for blurring the line, between
high admiration of the grace of God wherever it is seen in a human being, and religious service given to another creature. He considered the Roman Catholic
practice of celebrating saints' days and making intercessory requests addressed especially to Mary and other departed saints to be idolatry. His final thoughts
on Marian devotion and veneration are preserved in a sermon preached at Wittenberg only a month before his death:
</item 15>

<item 16>
Joseph Abiodun Adetiloye
Joseph Abiodun Adetiloye (Odo-Owa, Ekiti State, 25 December 1929 - Odo-Owa, Ekiti State, 14 December 2012) was the former Primate of the Church of Nigeria. He
was married briefly for 11 months, until his wife's death in 1968; they had a son.
</item 16>

<item 17>
Roman Catholic Archdiocese of Washington
Archdiocese of Washington Archidioecesis Vashingtonensis Location Country United States Territory District of Columbia plus counties of Montgomery, Prince
George's, St. Mary's, Calvert, and Charles in Maryland Ecclesiastical province Washington Statistics Area 2,104 sq mi (5,450 km) Population - Total - Catholics
(as of 2014) 2,867,377 630,823 (22.0%) Parishes 139 Information Denomination Roman Catholic Rite Roman Rite Established November 15, 1947 (70 years ago)
Cathedral Cathedral of St. Matthew the Apostle Patron saint St. Matthew Current leadership Pope Francis Metropolital Archbishop Cardinal Donald Wuerl Auxiliary
Bishops Mario E. Dorsonville Roy Edward Campbell Emeritus Bishops Theodore Edgar Cardinal McCarrick Francisco González Valer Website www.adw.org
</item 17>

<item 18>
Medardo Joseph Mazombwe
Medardo Joseph Mazombwe (24 September 1931 – 29 August 2013) was a Cardinal of the Catholic Church. He was the former Archbishop of the Roman Catholic
Archdiocese of Lusaka (1996–2006) and Bishop of the Roman Catholic Diocese of Chipata (1970–1996).
</item 18>

<item 19>
Kiri Territory
Kiri Territory is an administrative region in the Mai-Ndombe District of Bandundu Province, Democratic Republic of the Congo. The headquarters is the town of
Kiri.
</item 19>

<item 20>
Jesus Varela
Jesus Y. Varela (December 18, 1927 – February 23, 2018) is a Filipino prelate of the Catholic Church. He became the Bishop Emeritus of the Roman Catholic
Diocese of Sorsogon on his retirement on April 16, 2003. He was appointed bishop of Sorsogon on November 27, 1980 Prior to that he served as the first ever
sitting Bishop of then Diocese of Ozamiz. He also served as the Auxiliary Bishop of the Roman Catholic Archdiocese of Zamboanga and titular Bishop of Tatilti.
</item 20>
=== END ITEM id=a0a4213c6a0919c4 ===

=== ITEM id=fd5cae0a5faa5446 ===
Gold sentences and facts:
Sentence 0: Since the coronations in 1066 of both King Harold and William the Conqueror, coronations of English and British monarchs were held in the abbey. In 1216, Henry III was unable to be crowned in London when he first came to the throne, because the French prince Louis had taken control of the city, and so the king was crowned in Gloucester Cathedral. This coronation was deemed by the Pope to be improper, and a further coronation was held in the abbey on 17 May 1220. The Archbishop of Canterbury is the traditional cleric in the coronation ceremony.[citation needed]
  Fact 0.0: Coronations of English and British monarchs have been held in the abbey since the coronations in 1066 of both King Harold and William the Conqueror.
  Fact 0.1: In 1216, Henry III was unable to be crowned in London when he first came to the throne.
  Fact 0.2: In 1216, the French prince Louis had taken control of London.
  Fact 0.3: In 1216, Henry III was crowned in Gloucester Cathedral.
  Fact 0.4: The Pope deemed the 1216 coronation of Henry III in Gloucester Cathedral to be improper.
  Fact 0.5: A further coronation of Henry III was held in the abbey on 17 May 1220.
  Fact 0.6: The Archbishop of Canterbury is the traditional cleric in the coronation ceremony.
Sentence 1: The chapter house was built concurrently with the east parts of the abbey under Henry III, between about 1245 and 1253. It was restored by Sir George Gilbert Scott in 1872. The entrance is approached from the east cloister walk and includes a double doorway with a large tympanum above.
  Fact 1.0: The chapter house was built concurrently with the east parts of the abbey under Henry III.
  Fact 1.1: The chapter house was built between about 1245 and 1253.
  Fact 1.2: The chapter house was restored by Sir George Gilbert Scott in 1872.
  Fact 1.3: The entrance to the chapter house is approached from the east cloister walk.
  Fact 1.4: The chapter house entrance includes a double doorway with a large tympanum above.

Retrieved items:
<item 1>
George VI
Albert assumed the regnal name "George VI" to emphasise continuity with his father and restore confidence in the monarchy. The beginning of George VI's reign
was taken up by questions surrounding his predecessor and brother, whose titles, style and position were uncertain. He had been introduced as "His Royal
Highness Prince Edward" for the abdication broadcast, but George VI felt that by abdicating and renouncing the succession Edward had lost the right to bear
royal titles, including "Royal Highness". In settling the issue, George's first act as king was to confer upon his brother the title and style "His Royal
Highness The Duke of Windsor", but the Letters Patent creating the dukedom prevented any wife or children from bearing royal styles. George VI was also forced
to buy from Edward the royal residences of Balmoral Castle and Sandringham House, as these were private properties and did not pass to George VI automatically.
Three days after his accession, on his 41st birthday, he invested his wife, the new queen consort, with the Order of the Garter.
</item 1>

<item 2>
Elizabeth II
Despite the death of Queen Mary on 24 March, the coronation on 2 June 1953 went ahead as planned, as Mary had asked before she died. The ceremony in Westminster
Abbey, with the exception of the anointing and communion, was televised for the first time.[d] Elizabeth's coronation gown was embroidered on her instructions
with the floral emblems of Commonwealth countries: English Tudor rose; Scots thistle; Welsh leek; Irish shamrock; Australian wattle; Canadian maple leaf; New
Zealand silver fern; South African protea; lotus flowers for India and Ceylon; and Pakistan's wheat, cotton, and jute.
</item 2>

<item 3>
Church of St. Leodegar (Lucerne)
The Church of St. Leodegar (German: St. Leodegar im Hof or Hofkirche St. Leodegar) is a Roman Catholic church in the city of Lucerne, Switzerland. It was built
in parts from 1633 to 1639 on the foundation of the Roman basilica which had burnt in 1633. This church was one of the few built north of the Alps during the
Thirty Years War and one of the largest art history rich churches of the German late renaissance period.
</item 3>

<item 4>
African Meeting House
The façade of the African Meeting House is an adaptation of a design for a townhouse published by Boston architect Asher Benjamin. In addition to its religious
and educational activities, the meeting house became a place for celebrations and political and anti-slavery meetings. The African Meeting House was remodeled
by the congregation in the 1850s.
</item 4>

<item 5>
Royal assent
The government, consisting of the monarch and the ministers, will then usually approve the proposal and the sovereign and one of the ministers signs the
proposal with the addition of an enacting clause, thereafter notifying the States General that "The King assents to the proposal." It has happened in
exceptional circumstances that the government does not approve a law that has been passed in parliament. In such a case, neither the monarch nor a minister will
sign the bill, notifying the States General that "The King will keep the proposal under advisement." A law that has received royal assent will be published in
the State Magazine, with the original being kept in the archives of the King's Offices.
</item 5>

<item 6>
Presbyterianism
Following the restoration of the monarchy in 1660, Charles II, despite the initial support that he received from the Covenanters, reinstated an episcopal form
of government on the church.
</item 6>

<item 7>
Alboin
However, the "Prosopography of the Later Roman Empire" interprets events and sources differently, believing that Alboin married Chlothsind when already a king
in or shortly before 561, the year of Chlothar's death.
</item 7>

<item 8>
John, King of England
The character of John's relationship with his second wife, Isabella of Angoulême, is unclear. John married Isabella whilst she was relatively young – her exact
date of birth is uncertain, and estimates place her between at most 15 and more probably towards nine years old at the time of her marriage.[nb 15] Even by the
standards of the time, Isabella was married whilst very young. John did not provide a great deal of money for his wife's household and did not pass on much of
the revenue from her lands, to the extent that historian Nicholas Vincent has described him as being "downright mean" towards Isabella. Vincent concluded that
the marriage was not a particularly "amicable" one. Other aspects of their marriage suggest a closer, more positive relationship. Chroniclers recorded that John
had a "mad infatuation" with Isabella, and certainly John had conjugal relationships with Isabella between at least 1207 and 1215; they had five children. In
contrast to Vincent, historian William Chester Jordan concludes that the pair were a "companionable couple" who had a successful marriage by the standards of
the day.
</item 8>

<item 9>
Gothic architecture
The Palais des Papes in Avignon is the best complete large royal palace, alongside the Royal palace of Olite, built during the 13th and 14th centuries for the
kings of Navarre. The Malbork Castle built for the master of the Teutonic order is an example of Brick Gothic architecture. Partial survivals of former royal
residences include the Doge's Palace of Venice, the Palau de la Generalitat in Barcelona, built in the 15th century for the kings of Aragon, or the famous
Conciergerie, former palace of the kings of France, in Paris.
</item 9>

<item 10>
Westminster Abbey
King Edward's Chair (or St Edward's Chair), the throne on which English and British sovereigns have been seated at the moment of coronation, is housed within
the abbey and has been used at every coronation since 1308. From 1301 to 1996 (except for a short time in 1950 when it was temporarily stolen by Scottish
nationalists), the chair also housed the Stone of Scone upon which the kings of Scots are crowned. Although the Stone is now kept in Scotland, in Edinburgh
Castle, at future coronations it is intended that the Stone will be returned to St Edward's Chair for use during the coronation ceremony.[citation needed]
</item 10>

<item 11>
Szlachta
On 3 May 1505 King Alexander I Jagiellon granted the Act of "Nihil novi nisi commune consensu" (Latin: "I accept nothing new except by common consent"). This
forbade the king to pass any new law without the consent of the representatives of the nobility, in Sejm and Senat assembled, and thus greatly strengthened the
nobility's political position. Basically, this act transferred legislative power from the king to the Sejm. This date commonly marks the beginning of the First
Rzeczpospolita, the period of a szlachta-run "Commonwealth".
</item 11>

<item 12>
Westminster Abbey
The chapter house was built concurrently with the east parts of the abbey under Henry III, between about 1245 and 1253. It was restored by Sir George Gilbert
Scott in 1872. The entrance is approached from the east cloister walk and includes a double doorway with a large tympanum above.
</item 12>

<item 13>
House of Luxembourg
The House of Luxembourg (; ) was a late medieval European royal family, whose members between 1308 and 1437 ruled as King of the Romans and Holy Roman Emperors
as well as Kings of Bohemia ("Čeští králové, König von Böhmen") and Hungary. Their rule over the Holy Roman Empire was twice interrupted by the rival House of
Wittelsbach.
</item 13>

<item 14>
Napoleon
Napoleon's coronation took place on December 2, 1804. Two separate crowns were brought for the ceremony: a golden laurel wreath recalling the Roman Empire and a
replica of Charlemagne's crown. Napoleon entered the ceremony wearing the laurel wreath and kept it on his head throughout the proceedings. For the official
coronation, he raised the Charlemagne crown over his own head in a symbolic gesture, but never placed it on top because he was already wearing the golden
wreath. Instead he placed the crown on Josephine's head, the event commemorated in the officially sanctioned painting by Jacques-Louis David. Napoleon was also
crowned King of Italy, with the Iron Crown of Lombardy, at the Cathedral of Milan on May 26, 1805. He created eighteen Marshals of the Empire from amongst his
top generals to secure the allegiance of the army.
</item 14>

<item 15>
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
</item 15>

<item 16>
Catholic Church in England and Wales
The English Church was brought back under papal authority in 1553 and doctrinal and liturgical conformity at the beginning of the reign of Queen Mary I. The
restoration of papal authority was celebrated by the majority of the nation and enforced by the Marian persecutions against Protestants. Her harshness was a
success but at the cost of alienating a fairly large section of English society which had been moving away from some traditional Catholic devotional practices.
The English it seems were quite caught up with the reforming movement on the Continent. At the time they were neither Calvinist nor Lutheran, but certainly
leaning toward Protestantism (and by the late 16th century, were certainly Protestant).
</item 16>

<item 17>
Royal assent
In the United Kingdom, a bill is presented for royal assent after it has passed all the required stages in both the House of Commons and the House of Lords.
Under the Parliament Acts 1911 and 1949, the House of Commons may, under certain circumstances, direct that a bill be presented for assent despite lack of
passage by the House of Lords. Officially, assent is granted by the sovereign or by Lords Commissioners authorised to act by letters patent. It may be granted
in parliament or outside parliament; in the latter case, each house must be separately notified before the bill takes effect.
</item 17>

<item 18>
Westminster Abbey
The abbey was restored to the Benedictines under the Catholic Mary I of England, but they were again ejected under Elizabeth I in 1559. In 1560, Elizabeth
re-established Westminster as a "Royal Peculiar" – a church of the Church of England responsible directly to the Sovereign, rather than to a diocesan bishop –
and made it the Collegiate Church of St Peter (that is, a non-cathedral church with an attached chapter of canons, headed by a dean.) The last of Mary's abbots
was made the first dean.
</item 18>

<item 19>
Carlinville Chapter House
The Carlinville Chapter House is a historic building located at 111 S. Charles St. in Carlinville, Illinois. The building was constructed between 1909 and 1910
as a meetinghouse for Carlinville's chapter of the American Woman's League. The American Woman's League was a political and social organization founded by
magazine publisher Edward Gardner Lewis in 1908. The organization was created to promote feminist causes, particularly the women's suffrage movement; Lewis also
intended for the organization to promote and sell his women's magazines. Lewis commissioned the St. Louis architectural firm of Helfensteller, Hirsch & Watson
to design five classes of buildings which the League would use as meetinghouses. The Carlinville Chapter House is an example of a Class I building, which was
designed for clubs with 30 to 60 members. The building was designed in the Prairie School style and cost $1,200. After the club disbanded, the building was
converted to a private home.
</item 19>

<item 20>
Eton College
Not all boys who pass the College election examination choose to become King's Scholars. If they choose instead to belong to one of the 24 Oppidan Houses, they
are known as Oppidan Scholars. Oppidan scholarships may also be awarded for consistently performing with distinction in School and external examinations. To
gain an Oppidan Scholarship, a boy must have either three distinctions in a row or four throughout his career. Within the school, an Oppidan Scholar is entitled
to use the letters OS after his name.
</item 20>

<item 21>
Westminster Abbey
Since the coronations in 1066 of both King Harold and William the Conqueror, coronations of English and British monarchs were held in the abbey. In 1216, Henry
III was unable to be crowned in London when he first came to the throne, because the French prince Louis had taken control of the city, and so the king was
crowned in Gloucester Cathedral. This coronation was deemed by the Pope to be improper, and a further coronation was held in the abbey on 17 May 1220. The
Archbishop of Canterbury is the traditional cleric in the coronation ceremony.[citation needed]
</item 21>

<item 22>
John, King of England
Henry II wanted to secure the southern borders of Aquitaine and decided to betroth his youngest son to Alais, the daughter and heiress of Humbert III of Savoy.
As part of this agreement John was promised the future inheritance of Savoy, Piedmont, Maurienne, and the other possessions of Count Humbert. For his part in
the potential marriage alliance, Henry II transferred the castles of Chinon, Loudun and Mirebeau into John's name; as John was only five years old his father
would continue to control them for practical purposes. Henry the Young King was unimpressed by this; although he had yet to be granted control of any castles in
his new kingdom, these were effectively his future property and had been given away without consultation. Alais made the trip over the Alps and joined Henry
II's court, but she died before marrying John, which left the prince once again without an inheritance.
</item 22>

<item 23>
Canonization of Pope John XXIII and Pope John Paul II
Pope John XXIII (25 November 1881 – 3 June 1963) and Pope John Paul II (18 May 1920 – 2 April 2005) reigned as popes of the Roman Catholic Church and the
sovereigns of Vatican City (respectively from 1958 to 1963 and 1978 to 2005). Their canonizations were held on 27 April 2014. The decision to canonize was made
official by Pope Francis on 5 July 2013 following the recognition of a miracle attributed to the intercession of John Paul II, while John XXIII was canonized
for his merits of opening the Second Vatican Council. The date of the canonization was assigned on 30 September 2013.
</item 23>

<item 24>
Baynard's Castle
Baynard's Castle refers to buildings on two neighbouring sites in the City of London, between where Blackfriars station and St Paul's Cathedral now stand. The
first was a Norman fortification constructed by Ralph Baynard and demolished by King John in 1213. The second was a medieval palace built a short distance to
the southeast and destroyed in the Great Fire of London in 1666. According to Sir Walter Besant, "There was no house in [London] more interesting than this".
The original castle was built at the point where the old Roman walls and River Fleet met the River Thames, just east of what is now Blackfriars station. The
Norman castle stood for over a century before being demolished by King John in 1213. It appears to have been rebuilt after the barons' revolt, but the site was
sold in 1276 to form the precinct of the great priory of Blackfriars.
</item 24>

<item 25>
Westminster Abbey
Since 1066, when Harold Godwinson and William the Conqueror were crowned, the coronations of English and British monarchs have been held there. There have been
at least 16 royal weddings at the abbey since 1100. Two were of reigning monarchs (Henry I and Richard II), although, before 1919, there had been none for some
500 years.
</item 25>

<item 26>
Half crown (British coin)
The half crown was a denomination of British money, equivalent to two shillings and sixpence, or one - eighth of a pound. The half crown was first issued in
1549, in the reign of Edward VI. No half crowns were issued in the reign of Mary, but from the reign of Elizabeth I half crowns were issued in every reign
except Edward VIII, until the coins were discontinued in 1967.
</item 26>

<item 27>
Glorious Revolution
The Revolution permanently ended any chance of Catholicism becoming re-established in England. For British Catholics its effects were disastrous both socially
and politically: Catholics were denied the right to vote and sit in the Westminster Parliament for over a century; they were also denied commissions in the
army, and the monarch was forbidden to be Catholic or to marry a Catholic, this latter prohibition remaining in force until 2015. The Revolution led to limited
tolerance for Nonconformist Protestants, although it would be some time before they had full political rights. It has been argued, mainly by Whig historians,
that James's overthrow began modern English parliamentary democracy: the Bill of Rights 1689 has become one of the most important documents in the political
history of Britain and never since has the monarch held absolute power.
</item 27>

<item 28>
Westminster Abbey
Westminster Abbey is a collegiate church governed by the Dean and Chapter of Westminster, as established by Royal charter of Queen Elizabeth I in 1560, which
created it as the Collegiate Church of St Peter Westminster and a Royal Peculiar under the personal jurisdiction of the Sovereign. The members of the Chapter
are the Dean and four canons residentiary, assisted by the Receiver General and Chapter Clerk. One of the canons is also Rector of St Margaret's Church,
Westminster, and often holds also the post of Chaplain to the Speaker of the House of Commons.
</item 28>

<item 29>
Middle Ages
Charlemagne's court in Aachen was the centre of the cultural revival sometimes referred to as the "Carolingian Renaissance". Literacy increased, as did
development in the arts, architecture and jurisprudence, as well as liturgical and scriptural studies. The English monk Alcuin (d. 804) was invited to Aachen
and brought the education available in the monasteries of Northumbria. Charlemagne's chancery—or writing office—made use of a new script today known as
Carolingian minuscule,[M] allowing a common writing style that advanced communication across much of Europe. Charlemagne sponsored changes in church liturgy,
imposing the Roman form of church service on his domains, as well as the Gregorian chant in liturgical music for the churches. An important activity for
scholars during this period was the copying, correcting, and dissemination of basic works on religious and secular topics, with the aim of encouraging learning.
New works on religious topics and schoolbooks were also produced. Grammarians of the period modified the Latin language, changing it from the Classical Latin of
the Roman Empire into a more flexible form to fit the needs of the church and government.
</item 29>

<item 30>
King James Version
It was first printed by Robert Barker, the King's Printer, and was the third translation into English approved by the English Church authorities: The first had
been the Great Bible, commissioned in the reign of King Henry VIII (1535), and the second had been the Bishops' Bible, commissioned in the reign of Queen
Elizabeth I (1568). In January 1604, King James I convened the Hampton Court Conference, where a new English version was conceived in response to the problems
of the earlier translations perceived by the Puritans, a faction of the Church of England. The translation is noted for its ``majesty of style '', and has been
described as one of the most important books in English culture and a driving force in the shaping of the English - speaking world.
</item 30>

<item 31>
John, King of England
The new peace would only last for two years; war recommenced in the aftermath of John's decision in August 1200 to marry Isabella of Angoulême. In order to
remarry, John first needed to abandon Isabel, Countess of Gloucester, his first wife; John accomplished this by arguing that he had failed to get the necessary
papal permission to marry Isabel in the first place – as a cousin, John could not have legally wed her without this. It remains unclear why John chose to marry
Isabella of Angoulême. Contemporary chroniclers argued that John had fallen deeply in love with Isabella, and John may have been motivated by desire for an
apparently beautiful, if rather young, girl. On the other hand, the Angoumois lands that came with Isabella were strategically vital to John: by marrying
Isabella, John was acquiring a key land route between Poitou and Gascony, which significantly strengthened his grip on Aquitaine.[nb 5]
</item 31>

<item 32>
Couvent des Jacobins de la rue Saint-Honoré
The Couvent des Jacobins de la rue Saint-Honoré or Couvent de l'Annonciation was a Dominican monastery on rue Saint-Honoré in Paris. It was on the site of what
is now Place du Marché-Saint-Honoré. It is notable as the meeting place of the Jacobin Club during the French Revolution.
</item 32>

<item 33>
Buckingham Chantry Chapel
Buckingham Chantry Chapel (also known as the Old Latin School) is a 15th-century chapel and a National Trust property in Buckingham, Buckinghamshire, England.
The chapel is the oldest building in Buckingham and is noted in particular for its Norman doorway. Few buildings in Buckingham date to before the 18th century,
as a large fire destroyed much of the town in 1725. The chapel is a Grade II* listed building, being added to the list by English Heritage on 13 October 1952.
</item 33>

<item 34>
Succession to the British throne
Succession to the British throne is determined by descent, gender (for people born before October 2011), legitimacy, and religion. Under common law, the Crown
is inherited by a sovereign's children or by a childless sovereign's nearest collateral line. The Bill of Rights 1689 and the Act of Settlement 1701, restrict
succession to the throne to the legitimate Protestant descendants of Sophia of Hanover that are in ``communion with the Church of England ''. Spouses of Roman
Catholics were disqualified from 1689 until the law was amended in 2015. Protestant descendants of those excluded for being Roman Catholics are eligible.
</item 34>

<item 35>
John, King of England
John remained Lord of Ireland throughout his reign. He drew on the country for resources to fight his war with Philip on the continent. Conflict continued in
Ireland between the Anglo-Norman settlers and the indigenous Irish chieftains, with John manipulating both groups to expand his wealth and power in the country.
During Richard's rule, John had successfully increased the size of his lands in Ireland, and he continued this policy as king. In 1210 the king crossed into
Ireland with a large army to crush a rebellion by the Anglo-Norman lords; he reasserted his control of the country and used a new charter to order compliance
with English laws and customs in Ireland. John stopped short of trying to actively enforce this charter on the native Irish kingdoms, but historian David
Carpenter suspects that he might have done so, had the baronial conflict in England not intervened. Simmering tensions remained with the native Irish leaders
even after John left for England.
</item 35>

<item 36>
Battle of Höchst
The Battle of Höchst (20 June 1622) was fought between a combined Catholic League army led by Johan Tzerclaes, Count of Tilly and Gonzalo Fernández de Córdoba
and a Protestant army commanded by Christian the Younger, Duke of Brunswick-Lüneburg, close to the town of Höchst, today a suburb of the city of Frankfurt am
Main. The result was a one-sided Catholic League victory. . The action occurred during the Thirty Years' War.
</item 36>

<item 37>
Buckingham Palace
Various owners leased it from royal landlords and the freehold was the subject of frenzied speculation during the 17th century. By then, the old village of Eye
Cross had long since fallen into decay, and the area was mostly wasteland. Needing money, James I sold off part of the Crown freehold but retained part of the
site on which he established a 4-acre (16,000 m2) mulberry garden for the production of silk. (This is at the northwest corner of today's palace.) Clement
Walker in Anarchia Anglicana (1649) refers to "new-erected sodoms and spintries at the Mulberry Garden at S. James's"; this suggests it may have been a place of
debauchery. Eventually, in the late 17th century, the freehold was inherited from the property tycoon Sir Hugh Audley by the great heiress Mary Davies.
</item 37>

<item 38>
The Vision of Constantine (Bernini)
The Vision of Constantine is an equestrian sculpture by the Italian artist Gian Lorenzo Bernini, located in the Scala Regia by St. Peter's Basilica in Vatican
City. Originally commissioned as a free standing work of art within St. Peter's itself, the sculpture was finally unveiled in 1670 as an integral part of the
Scala Regia - Bernini's redesigned stairway between St. Peter's Basilica and the Vatican Palace. Unlike other large works by Bernini, art historians have
suggested that this work was almost entirely undertaken by him - no other sculptors have been recorded as receiving payment. Bernini's overall fee was 7,000
Roman scudi.
</item 38>

<item 39>
Richard Rawle
Richard Rawle was born in 1812 and educated at Trinity College, Cambridge. After graduation, he was ordained in 1839 and accepted the rectory of Cheadle,
Staffordshire. From 1847 to 1864 he was Principal of Codrington College Barbados and then (until his elevation to the Episcopate) Vicar of Tamworth. He died on
10 May 1889.
</item 39>

<item 40>
The Four and Twenty Elders Casting their Crowns before the Divine Throne
The Four and Twenty Elders Casting their Crowns before the Divine Throne is a pencil drawing and watercolour on paper by the English poet, painter and
printmaker William Blake. Created circa 1803–1805, the drawing has been held in London's Tate gallery since 1949. It is likely a visionary and hallucinatory
summary of scenes from Chapters 4 and 5 of the Book of Revelation when the throne of God was presented to the prophet Saint John the Divine.
</item 40>

<item 41>
Cardinal (Catholic Church)
In cities other than Rome, the name cardinal began to be applied to certain church men as a mark of honour. The earliest example of this occurs in a letter sent
by Pope Zacharias in 747 to Pippin III (the Short), ruler of the Franks, in which Zacharias applied the title to the priests of Paris to distinguish them from
country clergy. This meaning of the word spread rapidly, and from the 9th century various episcopal cities had a special class among the clergy known as
cardinals. The use of the title was reserved for the cardinals of Rome in 1567 by Pius V.
</item 41>

<item 42>
Westminster Abbey
Since the coronation of William the Conqueror in 1066, all coronations of English and British monarchs have been in Westminster Abbey. There have been at least
16 royal weddings at the abbey since 1100. Two were of reigning monarchs (Henry I and Richard II), although, before 1919, there had been none for some 500
years.
</item 42>

<item 43>
Allegory of Isabella d'Este's Coronation
The Allegory of Isabella d'Este's Coronation is a painting by the Italian Renaissance painter Lorenzo Costa the Elder, dating to about 1505-1506. It is
displayed in the Louvre Museum of Paris, France.
</item 43>

<item 44>
Crown Jewels of the United Kingdom
The Crown Jewels of the United Kingdom, originally the Crown Jewels of England, are 140 royal ceremonial objects kept in the Tower of London, which include the
regalia and vestments worn by British kings and queens at their coronations.
</item 44>

<item 45>
Pantheon, Rome
The Pantheon (/ ˈpænθiən / or US: / ˈpænθiɒn /; Latin: Pantheum, from Greek Πάνθειον Pantheion, ``(temple) of all the gods '') is a former Roman temple, now a
church, in Rome, Italy, on the site of an earlier temple commissioned by Marcus Agrippa during the reign of Augustus (27 BC -- 14 AD). The present building was
completed by the emperor Hadrian and probably dedicated about 126 AD. He retained Agrippa's original inscription, which has caused confusion over its date of
construction as the original Pantheon burned down, so it is not certain when the present one was built.
</item 45>

<item 46>
Marsuppini Coronation
The Marsuppini Coronation is a painting of the Coronation of the Virgin by the Italian Renaissance painter Filippo Lippi, dating to after 1444. It is in the
Pinacoteca Vaticana, Rome.
</item 46>

<item 47>
Anno Domini
On the continent of Europe, Anno Domini was introduced as the era of choice of the Carolingian Renaissance by the English cleric and scholar Alcuin in the late
eighth century. Its endorsement by Emperor Charlemagne and his successors popularizing the use of the epoch and spreading it throughout the Carolingian Empire
ultimately lies at the core of the system's prevalence. According to the Catholic Encyclopedia, popes continued to date documents according to regnal years for
some time, but usage of AD gradually became more common in Roman Catholic countries from the 11th to the 14th centuries. In 1422, Portugal became the last
Western European country to switch to the system begun by Dionysius. Eastern Orthodox countries only began to adopt AD instead of the Byzantine calendar in 1700
when Russia did so, with others adopting it in the 19th and 20th centuries.
</item 47>

<item 48>
Cardinal (Catholic Church)
In Latin, on the other hand, the [First name] Cardinal [Surname] order is used in the proclamation of the election of a new pope by the cardinal protodeacon:
"Annuntio vobis gaudium magnum; habemus Papam: Eminentissimum ac Reverendissimum Dominum, Dominum (first name) Sanctae Romanae Ecclesiae Cardinalem (last name),
..." (Meaning: "I announce to you a great joy; we have a Pope: The Most Eminent and Most Reverend Lord, Lord (first name) Cardinal of the Holy Roman Church
(last name), ...") This assumes that the new pope had been a cardinal just before becoming pope; the most recent election of a non-cardinal as pope was in 1378.
</item 48>

<item 49>
Georgian architecture
Georgian architecture is the name given in most English-speaking countries to the set of architectural styles current between 1714 and 1830. It is eponymous for
the first four British monarchs of the House of Hanover—George I, George II, George III, and George IV—who reigned in continuous succession from August 1714 to
June 1830. The style was revived in the late 19th century in the United States as Colonial Revival architecture and in the early 20th century in Great Britain
as Neo-Georgian architecture; in both it is also called Georgian Revival architecture. In America the term "Georgian" is generally used to describe all building
from the period, regardless of style; in Britain it is generally restricted to buildings that are "architectural in intention", and have stylistic
characteristics that are typical of the period, though that covers a wide range.
</item 49>

<item 50>
Robert Fitz Richard
Robert Fitz Richard (1064–1136) was an Anglo-Norman feudal baron of Little Dunmow, Essex and constable of Baynard's Castle in the City of London. His feudal
barony, the caput of which was at Little Dunmow in Essex, was granted to him by the king after it had been forfeited in 1110 by William Baynard, whose
grandfather Ralph Baynard was the first holder and the builder of Baynard's Castle in the City of London.
</item 50>
=== END ITEM id=fd5cae0a5faa5446 ===
