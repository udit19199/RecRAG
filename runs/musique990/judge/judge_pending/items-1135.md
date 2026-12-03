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

=== ITEM id=b47441f162c71276 ===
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
Sentence 1: The dynasty regrouped and defeated the Portuguese in 1613 and Siam in 1614. It restored a smaller, more manageable kingdom, encompassing Lower Myanmar, Upper Myanmar, Shan states, Lan Na and upper Tenasserim. The Restored Toungoo kings created a legal and political framework whose basic features would continue well into the 19th century. The crown completely replaced the hereditary chieftainships with appointed governorships in the entire Irrawaddy valley, and greatly reduced the hereditary rights of Shan chiefs. Its trade and secular administrative reforms built a prosperous economy for more than 80 years. From the 1720s onward, the kingdom was beset with repeated Meithei raids into Upper Myanmar and a nagging rebellion in Lan Na. In 1740, the Mon of Lower Myanmar founded the Restored Hanthawaddy Kingdom. Hanthawaddy forces sacked Ava in 1752, ending the 266-year-old Toungoo Dynasty.
  Fact 1.0: The dynasty regrouped and defeated the Portuguese in 1613.
  Fact 1.1: The dynasty defeated Siam in 1614.
  Fact 1.2: The dynasty restored a smaller, more manageable kingdom.
  Fact 1.3: The restored kingdom encompassed Lower Myanmar, Upper Myanmar, Shan states, Lan Na and upper Tenasserim.
  Fact 1.4: The Restored Toungoo kings created a legal and political framework whose basic features would continue well into the 19th century.
  Fact 1.5: The crown completely replaced hereditary chieftainships with appointed governorships in the entire Irrawaddy valley.
  Fact 1.6: The crown greatly reduced the hereditary rights of Shan chiefs.
  Fact 1.7: The dynasty's trade and secular administrative reforms built a prosperous economy for more than 80 years.
  Fact 1.8: From the 1720s onward, the kingdom was beset with repeated Meithei raids into Upper Myanmar.
  Fact 1.9: From the 1720s onward, the kingdom faced a nagging rebellion in Lan Na.
  Fact 1.10: In 1740, the Mon of Lower Myanmar founded the Restored Hanthawaddy Kingdom.
  Fact 1.11: Hanthawaddy forces sacked Ava in 1752.
  Fact 1.12: The sack of Ava in 1752 ended the 266-year-old Toungoo Dynasty.
Sentence 2: Khong is a district ("muang") of Champassack Province in southwestern Laos. The district borders Cambodia in the far south and is famous for the Khonephapheng Waterfalls and the Si Phan Don (4000 Islands) area.
  Fact 2.0: Khong is a district ("muang") of Champassack Province in southwestern Laos.
  Fact 2.1: Khong district borders Cambodia in the far south.
  Fact 2.2: Khong district is famous for the Khonephapheng Waterfalls.
  Fact 2.3: Khong district is famous for the Si Phan Don (4000 Islands) area.
Sentence 3: Myanmar (also known as Burma) is the northwestern-most country of mainland Southeast Asia, bordering China, India, Bangladesh, Thailand and Laos. It lies along the Indian and Eurasian Plates, to the southeast of the Himalayas. To its west is the Bay of Bengal and to its south is the Andaman Sea. It is strategically located near major Indian Ocean shipping lanes.
  Fact 3.0: Myanmar is also known as Burma.
  Fact 3.1: Myanmar is the northwestern-most country of mainland Southeast Asia.
  Fact 3.2: Myanmar borders China, India, Bangladesh, Thailand and Laos.
  Fact 3.3: Myanmar lies along the Indian and Eurasian Plates.
  Fact 3.4: Myanmar lies to the southeast of the Himalayas.
  Fact 3.5: The Bay of Bengal is to the west of Myanmar.
  Fact 3.6: The Andaman Sea is to the south of Myanmar.
  Fact 3.7: Myanmar is strategically located near major Indian Ocean shipping lanes.

Retrieved items:
<item 1>
British Raj
This system of governance was instituted on 28 June 1858, when, after the Indian Rebellion of 1857, the rule of the British East India Company was transferred
to the Crown in the person of Queen Victoria (who, in 1876, was proclaimed Empress of India). It lasted until 1947, when Britain ′ s Indian Empire was
partitioned into two sovereign dominion states: the Dominion of India (later the Republic of India) and the Dominion of Pakistan (later the Islamic Republic of
Pakistan, the eastern part of which, still later, became the People's Republic of Bangladesh). At the inception of the Raj in 1858, Lower Burma was already a
part of British India; Upper Burma was added in 1886, and the resulting union, Burma, was administered as an autonomous province until 1937, when it became a
separate British colony, gaining its own independence in 1948.
</item 1>

<item 2>
Myanmar
The most common way for travellers to enter the country seems to be by air. According to the website Lonely Planet, getting into Myanmar is problematic: "No bus
or train service connects Myanmar with another country, nor can you travel by car or motorcycle across the border – you must walk across.", and states that, "It
is not possible for foreigners to go to/from Myanmar by sea or river." There are a small number of border crossings that allow the passage of private vehicles,
such as the border between Ruili (China) to Mu-se, the border between Htee Kee (Myanmar) and Ban Phu Nam Ron (Thailand) (the most direct border between Dawei
and Kanchanaburi), and the border between Myawaddy (Myanmar) and Mae Sot (Thailand). At least one tourist company has successfully run commercial overland
routes through these borders since 2013. "From Mae Sai (Thailand) you can cross to Tachileik, but can only go as far as Kengtung. Those in Thailand on a visa
run can cross to Kawthaung but cannot venture farther into Myanmar."
</item 2>

<item 3>
Myanmar
For most of its independent years, the country has been engrossed in rampant ethnic strife and Burma's myriad ethnic groups have been involved in one of the
world's longest-running ongoing civil wars. During this time, the United Nations and several other organisations have reported consistent and systematic human
rights violations in the country. In 2011, the military junta was officially dissolved following a 2010 general election, and a nominally civilian government
was installed. While former military leaders still wield enormous power in the country, Burmese Military have taken steps toward relinquishing control of the
government. This, along with the release of Aung San Suu Kyi and political prisoners, has improved the country's human rights record and foreign relations, and
has led to the easing of trade and other economic sanctions. There is, however, continuing criticism of the government's treatment of the Muslim Rohingya
minority and its poor response to the religious clashes. In the landmark 2015 election, Aung San Suu Kyi's party won a majority in both houses, ending military
rule.
</item 3>

<item 4>
A Don
A Don is a village in south-eastern Laos near the border with Vietnam. It is located in Kaleum District in Sekong Province.
</item 4>

<item 5>
Muang Kham, Chiang Rai
Muang Kham () is a village and "tambon" (subdistrict) of Phan District, in Chiang Rai Province, Thailand. In 2005 it had a total population of 8837 people. The
"tambon" contains 17 villages.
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
Na Khaulom
Na Khaulom or Ban Na Khaulom is a village in Bolikhamsai Province, in western Laos. It lies in Paksan District, to the east by road from Nong Boua and Paksan
near the border with Thailand.Na Khaulom is the eastern point of the road leading out of Paksan. At Na Khaulom the road splits north-south. The small town of
Borikham lies to the north.
</item 7>

<item 8>
Coinage of India
The Gupta Empire produced large numbers of gold coins depicting the Gupta kings performing various rituals, as well as silver coins clearly influenced by those
of the earlier Western Satraps by Chandragupta II.
</item 8>

<item 9>
Phommathat
Phommathat was the fourth king of Lan Xang (Laos) (ruled 1428–1429). He was Lan Kham Deng's oldest son. He was king for only 10 months. He was assassinated by
Nang Keo Phimpha. He was succeeded by Yukhon.
</item 9>

<item 10>
An Phú District
An Phú is a district of An Giang Province in the Mekong Delta region of Vietnam on the border with Cambodia. An Phú juts out at the western edge of Vietnam into
Cambodia. As of 2003 the district had a population of 178,613. The district covers an area of 226 km². The district capital lies at An Phú town.
</item 10>

<item 11>
Thailand
Thailand (/ ˈtaɪlænd / TY - land), officially the Kingdom of Thailand and formerly known as Siam (until 1939 and again from 1946 to 1948), is a country at the
centre of the Indochinese peninsula in Southeast Asia. It is bordered to the north by Myanmar and Laos, to the east by Laos and Cambodia, to the south by the
Gulf of Thailand and Malaysia, and to the west by the Andaman Sea and the southern extremity of Myanmar. Its maritime boundaries include Vietnam in the Gulf of
Thailand to the southeast, and Indonesia and India on the Andaman Sea to the southwest. The capital and largest city is Bangkok. With around 69 million people,
Thailand is the 20th-most - populous country in the world.
</item 11>

<item 12>
Bang Bon District
Bang Bon (Thai: บางบอน, pronounced [bāːŋ bɔ̄ːn]) is one of the 50 districts (khet) of Bangkok, Thailand. Its neighbours, clockwise from north, are Bang Khae,
Phasi Charoen, Chom Thong, and Bang Khun Thian districts of Bangkok, Mueang Samut Sakhon District and Krathum Baen District of Samut Sakhon Province, and Nong
Khaem District of Bangkok.
</item 12>

<item 13>
French Algeria
Shortly after Louis Philippe's constitutional monarchy was overthrown in the revolution of 1848, the new government of the Second Republic ended Algeria's
status as a colony and declared in the 1848 Constitution the occupied lands an integral part of France. Three civil territories -- Alger, Oran, and Constantine
-- were organized as Departments of France (local administrative units) under a civilian government. This made them a part of France proper as opposed to a
colony. For the first time, French citizens in the civil territories elected their own councils and mayors; Muslims had to be appointed, could not hold more
than one - third of council seats, and could not serve as mayors or assistant mayors. The administration of territories outside the zones settled by colons
remained under the French Army. Local Muslim administration was allowed to continue under the supervision of French Army commanders, charged with maintaining
order in newly pacified regions, and the bureaux arabes. Theoretically, these areas were closed to European colonization.
</item 13>

<item 14>
Myanmar
The dynasty regrouped and defeated the Portuguese in 1613 and Siam in 1614. It restored a smaller, more manageable kingdom, encompassing Lower Myanmar, Upper
Myanmar, Shan states, Lan Na and upper Tenasserim. The Restored Toungoo kings created a legal and political framework whose basic features would continue well
into the 19th century. The crown completely replaced the hereditary chieftainships with appointed governorships in the entire Irrawaddy valley, and greatly
reduced the hereditary rights of Shan chiefs. Its trade and secular administrative reforms built a prosperous economy for more than 80 years. From the 1720s
onward, the kingdom was beset with repeated Meithei raids into Upper Myanmar and a nagging rebellion in Lan Na. In 1740, the Mon of Lower Myanmar founded the
Restored Hanthawaddy Kingdom. Hanthawaddy forces sacked Ava in 1752, ending the 266-year-old Toungoo Dynasty.
</item 14>

<item 15>
2020 AFC U-23 Championship qualification
Of the 47 AFC member associations, a total of 44 teams entered the competition. The final tournament hosts Thailand decided to participate in qualification
despite having automatically qualified for the final tournament.
</item 15>

<item 16>
Trairong Suwankiri
Trairong Suwankiri is decorated with the highest class (Knight Grand Cordon) of both the Order of the White Elephant and the Order of the Crown of Thailand.
</item 16>

<item 17>
Khong District, Laos
Khong is a district ("muang") of Champassack Province in southwestern Laos. The district borders Cambodia in the far south and is famous for the Khonephapheng
Waterfalls and the Si Phan Don (4000 Islands) area.
</item 17>

<item 18>
Laotian diaspora
The Laotian diaspora consists of roughly 800,000 (2.5 million estimated 2018 by Seangdao Somsy LHK LLX) people, both descendants of early emigrants from Laos,
as well as more recent refugees who escaped the country following its communist takeover as a result of the Laotian Civil War. The overwhelming majority of
overseas Laotians live in just three countries: Thailand, the United States, and France.
</item 18>

<item 19>
Heian period
Following Kammu's death in 806 and a succession struggle among his sons, two new offices were established in an effort to adjust the Taika-Taihō administrative
structure. Through the new Emperor's Private Office, the emperor could issue administrative edicts more directly and with more self-assurance than before. The
new Metropolitan Police Board replaced the largely ceremonial imperial guard units. While these two offices strengthened the emperor's position temporarily,
soon they and other Chinese-style structures were bypassed in the developing state. In 838 the end of the imperial-sanctioned missions to Tang China, which had
begun in 630, marked the effective end of Chinese influence. Tang China was in a state of decline, and Chinese Buddhists were severely persecuted, undermining
Japanese respect for Chinese institutions. Japan began to turn inward.
</item 19>

<item 20>
Ban Hinlat
Ban Hinlat is a fishing village in Mounlapamok District, Champasak Province, in southern Laos. It is located near the border with Cambodia.
</item 20>

<item 21>
Thailand
Thailand (/ ˈtaɪlænd / TY - land), officially the Kingdom of Thailand and formerly known as Siam, is a country at the center of the Southeast Asian Indochinese
peninsula composed of 76 provinces. At 513,120 km (198,120 sq mi) and over 68 million people, Thailand is the world's 50th largest country by total area and the
21st-most - populous country. The capital and largest city is Bangkok, a special administrative area. Thailand is bordered to the north by Myanmar and Laos, to
the east by Laos and Cambodia, to the south by the Gulf of Thailand and Malaysia, and to the west by the Andaman Sea and the southern extremity of Myanmar. Its
maritime boundaries include Vietnam in the Gulf of Thailand to the southeast, and Indonesia and India on the Andaman Sea to the southwest. Although nominally a
constitutional monarchy and parliamentary democracy, the most recent coup in 2014 established a de facto military dictatorship.
</item 21>

<item 22>
Brunei
Brunei ( ), officially the Nation of Brunei, the Abode of Peace (, Jawi: ), is a country located on the north coast of the island of Borneo in Southeast Asia.
Apart from its coastline with the South China Sea, the country is completely surrounded by the Malaysian state of Sarawak. It is separated into two parts by the
Sarawak district of Limbang. Brunei is the only sovereign state completely on the island of Borneo; the remainder of the island's territory is divided between
the nations of Malaysia and Indonesia. Brunei's population was in .
</item 22>

<item 23>
Names of Myanmar
Ma Thanegi records that the first use of the name 'Mranma' for the country is to be found on a 3 feet (91 cm) high stone inscription dated 597 ME (Traditional
Burmese calendar) or 1235 CE. The stone is from the reign of Kyaswa, (1234 - 1250) son of King Htilominlo (Nadaungmya), Bagan. It is written in early Burmese
script. Although the middle of the front side of this stone is damaged, the first line of the better - protected reverse side clearly shows မြန်မာပြည် (``Mranma
kingdom ''). The inscription is known as the 'Yadana Kon Htan Inscription'. At present it is in Bagan recorded as stone number 43 in the Archaeological
Department's collection.
</item 23>

<item 24>
Ou Reang Ov District
Ou Reang Ov District () is a district ("srok") located in Tboung Khmum Province, Cambodia. The district capital is Ou Reang Ov town located around 30 kilometres
south of the provincial capital of Kampong Cham by road. Ou Reang Ov lies on the border where Tboung Khmum, Kampong Cham and Prey Veng provinces meet; the town
of Prey Veng is only 42 kilometres away by road.
</item 24>

<item 25>
Mint (facility)
At about the same time, coins and mints appeared independently in China and spread to Korea and Japan. The manufacture of coins in the Roman Empire, dating from
about the 4th century BC, significantly influenced later development of coin minting in Europe.
</item 25>

<item 26>
Somalis
Somali people in the Horn of Africa are divided among different countries (Somalia, Djibouti, Ethiopia, and northeastern Kenya) that were artificially and some
might say arbitrarily partitioned by the former imperial powers. Pan-Somalism is an ideology that advocates the unification of all ethnic Somalis once part of
Somali empires such as the Ajuran Empire, the Adal Sultanate, the Gobroon Dynasty and the Dervish State under one flag and one nation. The Siad Barre regime
actively promoted Pan-Somalism, which eventually led to the Ogaden War between Somalia on one side, and Ethiopia, Cuba and the Soviet Union on the other.
</item 26>

<item 27>
Myanmar
Myanmar (myan-MAR i/miɑːnˈmɑːr/ mee-ahn-MAR, /miˈɛnmɑːr/ mee-EN-mar or /maɪˈænmɑːr/ my-AN-mar (also with the stress on first syllable); Burmese pronunciation:
[mjəmà]),[nb 1] officially the Republic of the Union of Myanmar and also known as Burma, is a sovereign state in Southeast Asia bordered by Bangladesh, India,
China, Laos and Thailand. One-third of Myanmar's total perimeter of 1,930 km (1,200 miles) forms an uninterrupted coastline along the Bay of Bengal and the
Andaman Sea. The country's 2014 census revealed a much lower population than expected, with 51 million people recorded. Myanmar is 676,578 square kilometres
(261,227 sq mi) in size. Its capital city is Naypyidaw and its largest city is Yangon (Rangoon).
</item 27>

<item 28>
Partition of India
The Partition of India was the division of British India in 1947 which accompanied the creation of two independent dominions, India and Pakistan. The Dominion
of India is today the Republic of India, and the Dominion of Pakistan is today the Islamic Republic of Pakistan and the People's Republic of Bangladesh. The
partition involved the division of three provinces, Assam, Bengal and the Punjab, based on district - wide Hindu or Muslim majorities. The boundary demarcating
India and Pakistan became known as the Radcliffe Line. It also involved the division of the British Indian Army, the Royal Indian Navy, the Indian Civil
Service, the railways, and the central treasury, between the two new dominions. The partition was set forth in the Indian Independence Act 1947 and resulted in
the dissolution of the British Raj, as the British government there was called. The two self - governing countries of Pakistan and India legally came into
existence at midnight on 14 -- 15 August 1947.
</item 28>

<item 29>
Chol Kiri District
Chol Kiri District () is a district ("srok") in the east of Kampong Chhnang Province, in central Cambodia. The district capital is Chol Kiri town located around
8 kilometres south of the provincial capital of Kampong Chhnang by road. Chol Kiri District is the easternmost district of Kampong Chhnang. The district shares
a border with Kampong Thom and Kampong Cham provinces to the east. Most of the district is low lying floodplain and the Tonlé Sap river runs through the
district roughly from north to south. This proximity to the river and the lack of high land make Chol Kiri one of the most flood prone districts in the country.
The Kampong Chhnang Department of Development has estimated that both Chol Kiri and Kampong Leaeng districts are flooded for six months of the year and that
after the floodwaters have receded drinking water sources are left contaminated.
</item 29>

<item 30>
History of Vietnam
In 207 BC, Qin warlord Triệu Đà (pinyin: Zhao Tuo) established his own independent kingdom in present - day Guangdong / Guangxi area. He proclaimed his new
kingdom as Nam Việt (pinyin: Nanyue), starting the Triệu dynasty. Triệu Đà later appointed himself a commandant of central Guangdong, closing the borders and
conquering neighboring districts and titled himself ``King of Nam Viet ''In 179 BC, he defeated King An Dương Vương and annexed Âu Lạc.
</item 30>

<item 31>
Khong Island
Khong Island or Don Khong is the largest island and the seat of administration in the Si Phan Don riverine archipelago located in the Mekong River, Khong
District, Champasak Province, southern Laos.
</item 31>

<item 32>
Ercole Manfredi
He made significant career progress through the court of King Vajiravudh, but left government office to work privately as the country was going through
political change which abolished absolute monarchy and decreased government employment of foreigners. However, by adopting a Thai identity and way of life,
marrying a Thai woman and settling down permanently, Manfredi remained a relevant and respected figure in Thai architecture, and later became a lecturer at
Chulalongkorn University. His works include various royal residences and public institutions, ranging in style from Venetian Gothic to modernist, and
incorporated Thai traditional styles as well. He contributed to much of Bangkok's architectural heritage, but no complete records of his works were kept.
</item 32>

<item 33>
Bodindecha
Chao Phraya Bodindecha (, , 1777–1849), personal name Sing Sinhaseni (), was one of the most prominent political and military figures of the early Bangkok
Rattanakosin Kingdom. Bodindecha was both a top military general () and Chief Minister in charge of civilian affairs as the "Akkhra Maha Senabodi" () of the
"Samuha Nayok" ) during the reign of King Rama III. He was known for putting down the Laotian Rebellion (1826–1828} (ปราบกบฎ) of Lord Anouvong of Vientiane
(เจ้าอนุวงศ์ เวียงจันทน์) and for campaigns during the Siamese-Vietnamese Wars of 1831–1834 and 1841–1845.
</item 33>

<item 34>
First Anglo-Burmese War
Fifteen thousand European and Indian soldiers died, together with an unknown number of Burmese military and civilian casualties. The high cost of the campaign
to the British, 5–13 million pounds sterling (£413 million – £1.07 billion as of 2018), contributed to a severe economic crisis in British India which cost the
East India Company its remaining privileges.For the Burmese Empire, it was the beginning of the end of their independence. The Third Burmese Empire, for a brief
time the terror of British India, was crippled and no longer a threat to the eastern frontier of British India. The Burmese would be crushed for years to come
by repaying the heavy indemnity of one million pounds (then US$5 million), a large sum at that time. The British would wage two more wars against a
much-weakened Burma, and swallow up the entire country by 1885.
</item 34>

<item 35>
Koh Sotin District
Koh Sotin District () is a district ("srok") located in Kampong Cham Province, Cambodia. The district capital is Chi Haer town located around 10 kilometres
south of the provincial capital of Kampong Cham by water, but some 42 kilometres by road. The district borders on the southern bank of the Mekong River and
includes the islands of Koh Sothin and Koh Mitt in its area.
</item 35>

<item 36>
Pacific War
The Axis states which assisted Japan included the authoritarian government of Thailand in World War II, which quickly formed a temporary alliance with the
Japanese in 1941, as the Japanese forces were already invading the peninsula of southern Thailand. The Phayap Army sent troops to invade and occupy northeastern
Burma, which was former Thai territory that had been annexed by Britain much earlier. Also involved were the Japanese puppet states of Manchukuo and Mengjiang
(consisting of most of Manchuria and parts of Inner Mongolia respectively), and the collaborationist Wang Jingwei regime (which controlled the coastal regions
of China).
</item 36>

<item 37>
Route 3 (Laos)
Route 3 is an important link in the north of Laos between China and Thailand. The 197 km route begins in the provincial capital Luang Namtha, Louang Namtha
Province, Laos. It runs southwestwards reaching the provincial capital of Ban Houayxay, Bokeo Province, on river Mekong. On completion of the Fourth Thai-Lao
Friendship Bridge it will end there. China is interested in improving traffic routes to Southeast Asia, to be financed with together with Thailand. China has
the main share in the expansion of highways in Laos. The Laotian section is part of the Kunming–Bangkok Expressway, which is part of the Asian Highway AH3.
</item 37>

<item 38>
Piang Luang
Piang Luang () is a "tambon" (subdistrict) of Wiang Haeng District, in Chiang Mai Province, Thailand. In 2005 it had a total population of 16,757 people. The
"tambon" contains 9 villages. The town lies near the border with Shan State, Burma.
</item 38>

<item 39>
Pacific War
The official policy of the U.S. Government is that Thailand was not an ally of the Axis, and that the United States was not at war with Thailand. The policy of
the U.S. Government ever since 1945 has been to treat Thailand not as a former enemy, but rather as a country which had been forced into certain actions by
Japanese blackmail, before being occupied by Japanese troops. Thailand has been treated by the United States in the same way as such other Axis-occupied
countries as Belgium, Czechoslovakia, Denmark, Greece, Norway, Poland, and the Netherlands.
</item 39>

<item 40>
Texas Revolution
The Texas Revolution (October 2, 1835 -- April 21, 1836) was a rebellion of colonists from the United States and Tejanos (Texas Mexicans) in putting up armed
resistance to the centralist government of Mexico. While the uprising was part of a larger one that included other provinces opposed to the regime of President
Antonio López de Santa Anna, the Mexican government believed the United States had instigated the Texas insurrection with the goal of annexation. The Mexican
Congress passed the Tornel Decree, declaring that any foreigners fighting against Mexican troops ``will be deemed pirates and dealt with as such, being citizens
of no nation presently at war with the Republic and fighting under no recognized flag. ''Only the province of Texas succeeded in breaking with Mexico,
establishing the Republic of Texas, and eventually being annexed by the United States.
</item 40>

<item 41>
Partition of India
The Partition of India was the division of British India in 1947 which accompanied the creation of two independent dominions, India and Pakistan. The Dominion
of India is today the Republic of India, and the Dominion of Pakistan is today the Islamic Republic of Pakistan and the People's Republic of Bangladesh. The
partition involved the division of two provinces, Bengal and the Punjab, based on district-wise Hindu or Muslim majorities. The boundary demarcating India and
Pakistan became known as the Radcliffe Line. It also involved the division of the British Indian Army, the Royal Indian Navy, the Indian Civil Service, the
railways, and the central treasury, between the two new dominions. The partition was set forth in the Indian Independence Act 1947 and resulted in the
dissolution of the British Raj, as the British government there was called. The two self - governing countries of Pakistan and India legally came into existence
at midnight on 14 -- 15 August 1947.
</item 41>

<item 42>
2008 Summer Olympics torch relay
Thailand: The April 18 relay through Bangkok was the Olympic flame's first visit to Thailand. The relay covered just over 10 km, and included Bangkok's
Chinatown. The torch was carried past Democracy Monument, Chitralada Palace and a number of other city landmarks. M.R. Narisa Chakrabongse, Green World
Foundation (GWF) chairwoman, withdrew from the torch-running ceremony, protesting against China's actions in Tibet. Several hundred protesters were present,
along with Olympic supporters. Thai authorities threatened to arrest foreign protesters and ban them from future entry into Thailand. A coalition of Thai human
rights groups announced that it would organise a "small demonstration" during the relay, and several hundred people did indeed take part in protests, facing
Beijing supporters. Intended torchbearer Mom Rajawongse Narissara Chakrabongse boycotted the relay, to protest against China's actions in Tibet. In Bangkok,
students told the media that the Chinese Embassy provided them with transportation and gave them shirts to wear.
</item 42>

<item 43>
British Empire
Burma, which had been administered as part of the British Raj, and Sri Lanka gained their independence the following year in 1948. India, Pakistan and Sri Lanka
became members of the Commonwealth, while Burma chose not to join.
</item 43>

<item 44>
Myanmar
The Burmese regime has attempted to forcibly expel Rohingya and bring in non-Rohingyas to replace them—this policy has resulted in the expulsion of
approximately half of the 800,000 Rohingya from Burma, while the Rohingya people have been described as "among the world's least wanted" and "one of the world's
most persecuted minorities." But the origin of ‘most persecuted minority’ statement is unclear.
</item 44>

<item 45>
Pakxan
Paksane, Paksan or Muang Pakxan (Lao ປາກຊັນ) () is a town in Bolikhamsai Province, in western Laos. It is the capital of Paksan District. The Nam Xan River
joins the Mekong River at Paksan on the border with Thailand, opposite Bung Kan. Paksan is well connected to the south of Laos by Route 13.
</item 45>

<item 46>
Dutch Republic
In 1579 a number of the northern provinces of the Low Countries signed the Union of Utrecht, in which they promised to support each other in their defence
against the Spanish army. This was followed in 1581 by the Act of Abjuration, the declaration of independence of the provinces from Philip II.
</item 46>

<item 47>
Myanmar
The Rohingya people have consistently faced human rights abuses by the Burmese regime that has refused to acknowledge them as Burmese citizens (despite some of
them having lived in Burma for over three generations)—the Rohingya have been denied Burmese citizenship since the enactment of a 1982 citizenship law. The law
created three categories of citizenship: citizenship, associate citizenship, and naturalised citizenship. Citizenship is given to those who belong to one of the
national races such as Kachin, Kayah (Karenni), Karen, Chin, Burman, Mon, Rakhine, Shan, Kaman, or Zerbadee. Associate citizenship is given to those who cannot
prove their ancestors settled in Myanmar before 1823, but can prove they have one grandparent, or pre-1823 ancestor, who was a citizen of another country, as
well as people who applied for citizenship in 1948 and qualified then by those laws. Naturalized citizenship is only given to those who have at least one parent
with one of these types of Burmese citizenship or can provide "conclusive evidence" that their parents entered and resided in Burma prior to independence in
1948.
</item 47>

<item 48>
First Anglo-Burmese War
The First Anglo-Burmese War, also known as the First Burma War, (Burmese: ပထမ အင်္ဂလိပ် မြန်မာ စစ်; [pətʰəma̰ ɪ́ɴɡəleiʔ mjəmà sɪʔ]; 5 March 1824 – 24 February
1826) was the first of three wars fought between the British and Burmese empires in the 19th century. The war, which began primarily over the control of
Northeastern India, ended in a decisive British victory, giving the British total control of Assam, Manipur, Cachar and Jaintia as well as Arakan Province and
Tenasserim. The Burmese were also forced to pay an indemnity of one million pounds sterling, and sign a commercial treaty.This war was the longest and most
expensive war in British Indian history.
</item 48>

<item 49>
Qing dynasty
Early during the Taiping Rebellion, Qing forces suffered a series of disastrous defeats culminating in the loss of the regional capital city of Nanjing in 1853.
Shortly thereafter, a Taiping expeditionary force penetrated as far north as the suburbs of Tianjin, the imperial heartlands. In desperation the Qing court
ordered a Chinese official, Zeng Guofan, to organize regional and village militias into an emergency army called tuanlian. Zeng Guofan's strategy was to rely on
local gentry to raise a new type of military organization from those provinces that the Taiping rebels directly threatened. This new force became known as the
Xiang Army, named after the Hunan region where it was raised. The Xiang Army was a hybrid of local militia and a standing army. It was given professional
training, but was paid for out of regional coffers and funds its commanders — mostly members of the Chinese gentry — could muster. The Xiang Army and its
successor, the Huai Army, created by Zeng Guofan's colleague and mentee Li Hongzhang, were collectively called the "Yong Ying" (Brave Camp).
</item 49>

<item 50>
A Lưới District
A Lưới is a rural district of Thừa Thiên-Huế Province in the North Central Coast region of Vietnam. It is located west in the highly mountainous area of A Shau
Valley bordering Laos. The population includes many Bru, Hoa and Tà Ôi people. As of 2003 the district had a population of 38,616. The district covers an area
of 1,229 km² and its capital lies at A Lưới, a former French airfield, later used by the Americans in Operation Delaware and then by the North Vietnamese for
courier flights.
</item 50>
=== END ITEM id=b47441f162c71276 ===

=== ITEM id=4c676a9d8e552eeb ===
Gold sentences and facts:
Sentence 0: The One Hundred Fourteenth United States Congress was a meeting of the legislative branch of the United States federal government, composed of the United States Senate and the United States House of Representatives. It met in Washington, D.C. from January 3, 2015, to January 3, 2017, during the final two full years of Barack Obama's presidency. The 2014 elections gave the Republicans control of the Senate (and control of both houses of Congress) for the first time since the 109th Congress. With 248 seats in the House of Representatives and 54 seats in the Senate, this Congress began with the largest Republican majority since the 71st Congress of 1929 -- 1931.
  Fact 0.0: The One Hundred Fourteenth United States Congress was a meeting of the legislative branch of the U.S. federal government.
  Fact 0.1: The 114th Congress was composed of the United States Senate and the United States House of Representatives.
  Fact 0.2: The 114th Congress met in Washington, D.C. from January 3, 2015, to January 3, 2017.
  Fact 0.3: The 114th Congress met during the final two full years of Barack Obama's presidency.
  Fact 0.4: The 2014 elections gave the Republicans control of the Senate.
  Fact 0.5: The 2014 elections gave the Republicans control of both houses of Congress.
  Fact 0.6: This control of the Senate was the first time Republicans had it since the 109th Congress.
  Fact 0.7: The 114th Congress began with 248 seats in the House of Representatives.
  Fact 0.8: The 114th Congress began with 54 seats in the Senate.
  Fact 0.9: The 114th Congress began with the largest Republican majority since the 71st Congress of 1929–1931.
Sentence 1: The heads of the executive departments and all other federal agency heads are nominated by the President and then presented to the Senate for confirmation or rejection by a simple majority (although before the use of the ``nuclear option ''during the 113th US Congress, they could have been blocked by filibuster, requiring cloture to be invoked by ​ ⁄ supermajority to further consideration). If approved, they receive their commission scroll, are sworn in and then begin their duties.
  Fact 1.0: The heads of the executive departments are nominated by the President.
  Fact 1.1: All other federal agency heads are nominated by the President.
  Fact 1.2: The heads of executive departments and other federal agency heads are presented to the Senate for confirmation or rejection by a simple majority.
  Fact 1.3: Before the use of the "nuclear option" during the 113th US Congress, nominees could have been blocked by filibuster.
  Fact 1.4: Before the "nuclear option," blocking a nominee by filibuster required cloture to be invoked by a supermajority to further consideration.
  Fact 1.5: If approved, the heads receive their commission scroll.
  Fact 1.6: If approved, the heads are sworn in and then begin their duties.
Sentence 2: The Republicans regained the majority of the Senate in the 114th Congress, which started in January 2015; the Republicans had not controlled the Senate since January 2007. They had needed a net gain of at least six seats to obtain a majority. They held all of their seats, and gained nine Democratic - held seats. Republicans defeated five Democratic incumbents:
  Fact 2.0: The Republicans regained the majority of the Senate in the 114th Congress, which started in January 2015.
  Fact 2.1: The Republicans had not controlled the Senate since January 2007.
  Fact 2.2: The Republicans needed a net gain of at least six seats to obtain a Senate majority.
  Fact 2.3: The Republicans held all of their seats.
  Fact 2.4: The Republicans gained nine Democratic-held seats.
  Fact 2.5: The Republicans defeated five Democratic incumbents.

Retrieved items:
<item 1>
114th United States Congress
The One Hundred Fourteenth United States Congress was a meeting of the legislative branch of the United States federal government, composed of the United States
Senate and the United States House of Representatives. It met in Washington, D.C. from January 3, 2015, to January 3, 2017, during the final two full years of
Barack Obama's presidency. The 2014 elections gave the Republicans control of the Senate (and control of both houses of Congress) for the first time since the
109th Congress. With 248 seats in the House of Representatives and 54 seats in the Senate, this Congress began with the largest Republican majority since the
71st Congress of 1929 -- 1931.
</item 1>

<item 2>
Party leaders of the United States House of Representatives
Party leaders and whips of the United States House of Representatives, also known as floor leaders, are elected by their respective parties in a closed - door
caucus by secret ballot. With the Republicans holding a majority of seats and the Democrats holding a minority, the current leaders are: Majority Leader Kevin
McCarthy, Majority Whip Steve Scalise, Minority Leader Nancy Pelosi, and Minority Whip Steny Hoyer.
</item 2>

<item 3>
2008 United States Senate elections
Going into these elections, the Senate consisted of 49 Democrats, 49 Republicans, and two Independents who caucused with the Democrats, giving the Democratic
caucus the slightest 51 - 49 majority. Of the seats up for election in 2008, 23 were held by Republicans and 12 by Democrats. The Republicans, who openly
conceded early on that they would n't be able to regain the majority in 2008, lost eight seats. This election was the second cycle in a row in which no seats
switched from Democratic to Republican. In addition, this was the largest Democratic Senate gain since 1986, when they also won eight seats. These elections
marked the first time since 1964 in which a Democratic presidential candidate won the White House with Senate coattails. Finally, 2008 was the first
presidential election year since 1948 in which Senate Class 2 saw net gains for the winning presidential candidate's party.
</item 3>

<item 4>
2014 United States Senate elections
The Republicans regained the majority of the Senate in the 114th Congress, which started in January 2015; the Republicans had not controlled the Senate since
January 2007. They had needed a net gain of at least six seats to obtain a majority. They held all of their seats, and gained nine Democratic - held seats.
Republicans defeated five Democratic incumbents:
</item 4>

<item 5>
Party leaders of the United States House of Representatives
In addition, the minority leader has a number of other institutional functions. For instance, the minority leader is sometimes statutorily authorized to appoint
individuals to certain federal entities; he or she and the majority leader each name three Members to serve as Private Calendar objectors; he or she is
consulted with respect to reconvening the House per the usual formulation of conditional concurrent adjournment resolutions; he or she is a traditional member
of the House Office Building Commission; he or she is a member of the United States Capitol Preservation Commission; and he or she may, after consultation with
the Speaker, convene an early organizational party caucus or conference. Informally, the minority leader maintains ties with majority party leaders to learn
about the schedule and other House matters and forges agreements or understandings with them insofar as feasible.
</item 5>

<item 6>
110th United States Congress
The Democratic Party controlled a majority in both chambers for the first time since the end of the 103rd Congress in 1995. Although the Democrats held fewer
than 50 Senate seats, they had an operational majority because the two independent senators caucused with the Democrats for organizational purposes. No
Democratic - held seats had fallen to the Republican Party in the 2006 elections. Democrat Nancy Pelosi became the first woman Speaker of the House. The House
also received the first Muslim (Keith Ellison) and Buddhist (Hank Johnson and Mazie Hirono) members of Congress.
</item 6>

<item 7>
Party leaders of the United States House of Representatives
Starting with Republican Nicholas Longworth in 1925, and continued through the Democrats' control of the House from 1931 to 1995, save for Republican majorities
in 1947–49 and 1953–55, all majority leaders have directly ascended to the Speakership brought upon by the retirement of the incumbent. The only exceptions
during this period were Charles A. Halleck who became Republican House leader and Minority Leader from 1959 to 1965, Hale Boggs who died in a plane crash, and
Dick Gephardt who became the Democrats' House leader but as Minority Leader since his party lost control in the 1994 midterm elections. Since 1995, the only
Majority Leader to become Speaker is John Boehner, though indirectly as his party lost control in the 2006 midterms elections. He subsequently served as
Republican House leader and Minority Leader from 2007 to 2011 and then was elected Speaker when the House reconvened in 2011.
</item 7>

<item 8>
Party leaders of the United States House of Representatives
In 1998, with Speaker Newt Gingrich announcing his resignation, both Majority Leader Dick Armey and Majority Whip Tom DeLay did not contest the Speakership
which eventually went to Chief Deputy Whip Dennis Hastert.
</item 8>

<item 9>
Party leaders of the United States Senate
The Senate is currently composed of 51 Republicans, 47 Democrats, and 2 independents, both of whom caucus with the Democrats.
</item 9>

<item 10>
Cabinet of the United States
The heads of the executive departments and all other federal agency heads are nominated by the President and then presented to the Senate for confirmation or
rejection by a simple majority (although before the use of the ``nuclear option ''during the 113th US Congress, they could have been blocked by filibuster,
requiring cloture to be invoked by ​ ⁄ supermajority to further consideration). If approved, they receive their commission scroll, are sworn in and then begin
their duties.
</item 10>
=== END ITEM id=4c676a9d8e552eeb ===

=== ITEM id=cdbc3e4b4efa8ef8 ===
Gold sentences and facts:
Sentence 0: In 1964, CBS established its own UK distribution with the acquisition of Oriole Records. EMI continued to distribute Epic and Okeh label material on the Columbia label in the UK until the distribution deal with EMI expired in 1968 when CBS took over distribution.
  Fact 0.0: In 1964, CBS established its own UK distribution.
  Fact 0.1: CBS established its UK distribution through the acquisition of Oriole Records.
  Fact 0.2: EMI continued to distribute Epic and Okeh label material on the Columbia label in the UK until 1968.
  Fact 0.3: The distribution deal with EMI expired in 1968.
  Fact 0.4: When the EMI distribution deal expired in 1968, CBS took over distribution.
Sentence 1: Highway to Heaven is an American television drama series that ran on NBC from 1984 to 1989. The series aired for five seasons, running a total of 111 episodes. The series starred Michael Landon as Jonathan Smith, and Victor French—-Landon's co-star from "Little House on the Prairie"-—as Mark Gordon. Jonathan is an angel who has been stripped of his wings and is now "on probation", sent to Earth. He meets Mark, a retired policeman now bouncing from job to job. At first distrustful of Jonathan, Mark comes to realize his true nature and is then given a job: to assist Jonathan in helping troubled people on Earth. Jonathan and Mark are given assignments by "The Boss" (i.e. God), where they are required to use their humanity to help various troubled souls overcome their problems.
  Fact 1.0: Highway to Heaven is an American television drama series.
  Fact 1.1: Highway to Heaven ran on NBC from 1984 to 1989.
  Fact 1.2: Highway to Heaven aired for five seasons.
  Fact 1.3: Highway to Heaven ran a total of 111 episodes.
  Fact 1.4: Highway to Heaven starred Michael Landon as Jonathan Smith.
  Fact 1.5: Highway to Heaven starred Victor French as Mark Gordon.
  Fact 1.6: Victor French was Michael Landon's co-star from Little House on the Prairie.
  Fact 1.7: Jonathan is an angel who has been stripped of his wings.
  Fact 1.8: Jonathan is now 'on probation'.
  Fact 1.9: Jonathan was sent to Earth.
  Fact 1.10: Jonathan meets Mark.
  Fact 1.11: Mark is a retired policeman now bouncing from job to job.
  Fact 1.12: At first Mark is distrustful of Jonathan.
  Fact 1.13: Mark comes to realize Jonathan's true nature.
  Fact 1.14: Mark is then given a job: to assist Jonathan in helping troubled people on Earth.
  Fact 1.15: Jonathan and Mark are given assignments by 'The Boss' (i.e. God).
  Fact 1.16: Jonathan and Mark are required to use their humanity to help various troubled souls overcome their problems.
Sentence 2: The television industry developed in New York and is a significant employer in the city's economy. The three major American broadcast networks are all headquartered in New York: ABC, CBS, and NBC. Many cable networks are based in the city as well, including MTV, Fox News, HBO, Showtime, Bravo, Food Network, AMC, and Comedy Central. The City of New York operates a public broadcast service, NYCTV, that has produced several original Emmy Award-winning shows covering music and culture in city neighborhoods and city government.
  Fact 2.0: The television industry developed in New York.
  Fact 2.1: The television industry is a significant employer in New York City's economy.
  Fact 2.2: The three major American broadcast networks are headquartered in New York.
  Fact 2.3: ABC is headquartered in New York.
  Fact 2.4: CBS is headquartered in New York.
  Fact 2.5: NBC is headquartered in New York.
  Fact 2.6: Many cable networks are based in New York City.
  Fact 2.7: Cable networks based in New York City include MTV, Fox News, HBO, Showtime, Bravo, Food Network, AMC, and Comedy Central.
  Fact 2.8: The City of New York operates a public broadcast service, NYCTV.
  Fact 2.9: NYCTV has produced several original Emmy Award-winning shows.
  Fact 2.10: These shows cover music and culture in city neighborhoods and city government.

Retrieved items:
<item 1>
Apple Records
Apple Records is a record label founded by the Beatles in 1968 as a division of Apple Corps Ltd. It was initially intended as a creative outlet for the Beatles,
both as a group and individually, plus a selection of other artists including Mary Hopkin, James Taylor, Badfinger, and Billy Preston. In practice, the roster
had become dominated by the mid-1970s with releases of the former Beatles as solo artists. Allen Klein managed the label from 1969 to 1973, then it was managed
by Neil Aspinall on behalf of the Beatles and their heirs. Aspinall retired in 2007 and was replaced by Jeff Jones.
</item 1>

<item 2>
Highway to Heaven
Highway to Heaven is an American television drama series that ran on NBC from 1984 to 1989. The series aired for five seasons, running a total of 111 episodes.
The series starred Michael Landon as Jonathan Smith, and Victor French—-Landon's co-star from "Little House on the Prairie"-—as Mark Gordon. Jonathan is an
angel who has been stripped of his wings and is now "on probation", sent to Earth. He meets Mark, a retired policeman now bouncing from job to job. At first
distrustful of Jonathan, Mark comes to realize his true nature and is then given a job: to assist Jonathan in helping troubled people on Earth. Jonathan and
Mark are given assignments by "The Boss" (i.e. God), where they are required to use their humanity to help various troubled souls overcome their problems.
</item 2>

<item 3>
BBC Television
The domestic TV BBC television channels are broadcast without any commercial advertising and collectively they account for more than 30% of all UK viewing. The
services are funded by a television licence.
</item 3>

<item 4>
Sony Music
In 1964, CBS established its own UK distribution with the acquisition of Oriole Records. EMI continued to distribute Epic and Okeh label material on the
Columbia label in the UK until the distribution deal with EMI expired in 1968 when CBS took over distribution.
</item 4>

<item 5>
Kirtland Records
In 2003, John Kirtland co-founded Kirtland Records with his wife, The Polyphonic Spree choir member Jenny Kirtland. Kirtland Records leveraged the Bush back
catalog rights to secure a national distribution deal with RED Distribution, which remains the label's distributor. Kirtland Records went on to become the
record label for a number of Texas-based indie bands, including the Burden Brothers, The Polyphonic Spree, Toadies, The Vanished, and Sarah Jaffe.
</item 5>

<item 6>
Necessary Records
Necessary Records is a record label based in the UK, founded by Warren Clarke, a former A&R executive at London Records and Edel, in 2003. Clarke describes that
the label was born out of a creative necessity. "It's an outlet for records that should and must be heard. An outlet for artists that deserve to and will, touch
the widest possible audience."
</item 6>

<item 7>
Hux Records
Hux Records is a British record label based in England, which was launched in 1998. They specialise in releasing old material, especially in unreleased BBC
recordings such as John Peel Sessions and BBC Radio 1 concerts. Hux has gained a reputation as an excellent independent record label, offering an eclectic
selection of classic archive recordings. Hux has also re-released recordings by such artists as Malcolm Morley's Sam Apple Pie and Help Yourself; and Man's
debut album, which was recorded in 1976 but not released latterly (the master tapes were lost and only discovered recently).
</item 7>

<item 8>
Sky UK
The service started on 1 September 1993 based on the idea from the then chief executive officer, Sam Chisholm and Rupert Murdoch, of converting the company
business strategy to an entirely fee-based concept. The new package included four channels formerly available free-to-air, broadcasting on Astra's satellites,
as well as introducing new channels. The service continued until the closure of BSkyB's analogue service on 27 September 2001, due to the launch and expansion
of the Sky Digital platform. Some of the channels did broadcast either in the clear or soft encrypted (whereby a Videocrypt decoder was required to decode,
without a subscription card) prior to their addition to the Sky Multichannels package. Within two months of the launch, BSkyB gained 400,000 new subscribers,
with the majority taking at least one premium channel as well, which helped BSkyB reach 3.5 million households by mid-1994. Michael Grade criticized the
operations in front of the Select Committee on National Heritage, mainly for the lack of original programming on many of the new channels.
</item 8>

<item 9>
Hallmark Movies & Mysteries
Hallmark Movies & Mysteries Launched January 20, 2004; 14 years ago (2004 - 01 - 20) Owned by Crown Media Holdings Picture format 1080i (HDTV) (HD feed
downgraded to letterboxed 480i for SDTVs) Country United States Language English Broadcast area Nationwide Headquarters Studio City, Los Angeles, California
Formerly called Hallmark Movie Channel (2004 -- 2014) Sister channel (s) Hallmark Channel Hallmark Drama Website Official website Availability Satellite DirecTV
565 (HD) Dish Network 187 (HD / SD) 9444 (HD) Cable Available on many cable systems check local listings IPTV Verizon FiOS 739 (HD) 239 (SD) AT&T U-verse 1366
(HD) 366 (SD) Sling TV Internet Protocol television PlayStation Vue Internet Protocol television
</item 9>

<item 10>
The Right Stuff Records
The Right Stuff Records is a reissue record label that was part of EMI, which is now owned by Universal Music Group and is based out of Santa Monica,
California.
</item 10>
=== END ITEM id=cdbc3e4b4efa8ef8 ===

=== ITEM id=2e75f603004388b2 ===
Gold sentences and facts:
Sentence 0: In Greek mythology, Epigoni (; from , meaning "offspring") are the sons of the Argive heroes who had fought and been killed in the first Theban war, the subject of the "Thebaid", in which Polynices and six allies (the Seven Against Thebes) attacked Thebes because Polynices' brother, Eteocles, refused to give up the throne as promised. The second Theban war, also called the war of the Epigoni, occurred ten years later, when the Epigoni, wishing to avenge the death of their fathers, attacked Thebes.
  Fact 0.0: Epigoni are figures in Greek mythology.
  Fact 0.1: Epigoni means offspring.
  Fact 0.2: The Epigoni are the sons of the Argive heroes.
  Fact 0.3: The Argive heroes fought in the first Theban war and were killed in it.
  Fact 0.4: The first Theban war is the subject of the "Thebaid".
  Fact 0.5: Polynices and six allies, the Seven Against Thebes, attacked Thebes.
  Fact 0.6: Polynices attacked Thebes because his brother Eteocles refused to give up the throne as promised.
  Fact 0.7: The second Theban war, also called the war of the Epigoni, occurred ten years after the first.
  Fact 0.8: In the second Theban war, the Epigoni attacked Thebes.
  Fact 0.9: The Epigoni wished to avenge the death of their fathers.
Sentence 1: Aegialeus was identified as one of the Epigoni, who avenged their fathers' disastrous attack on the city of Thebes by retaking the city, by both Pausanias and Hellanikos. While his father was the only one of the Seven Against Thebes who did not die in the battle, Aegialeus was the only one of the leaders of the Epigoni who was killed when they retook the city. Laodamas, the son of Eteocles, killed him at Glisas, and he was buried at Pagae in Megaris. Adrastus died of grief after his son's death, and Diomedes, Adrastus' grandson by his daughter Deipyle, succeeded him. Aegialeus' son was Cyanippus, who took the throne following the exile of Diomedes. He was worshipped as a hero at Pegae in Megaris, and it was believed that his body had been conveyed thither from Thebes and been buried there
  Fact 1.0: Aegialeus was identified as one of the Epigoni by Pausanias.
  Fact 1.1: Aegialeus was identified as one of the Epigoni by Hellanikos.
  Fact 1.2: The Epigoni avenged their fathers' disastrous attack on the city of Thebes by retaking the city.
  Fact 1.3: Aegialeus's father was the only one of the Seven Against Thebes who did not die in the battle.
  Fact 1.4: Aegialeus was the only one of the leaders of the Epigoni who was killed when they retook the city.
  Fact 1.5: Laodamas, the son of Eteocles, killed Aegialeus at Glisas.
  Fact 1.6: Aegialeus was buried at Pagae in Megaris.
  Fact 1.7: Adrastus died of grief after his son's death.
  Fact 1.8: Diomedes was Adrastus' grandson by his daughter Deipyle.
  Fact 1.9: Diomedes succeeded Adrastus.
  Fact 1.10: Aegialeus' son was Cyanippus.
  Fact 1.11: Cyanippus took the throne following the exile of Diomedes.
  Fact 1.12: Aegialeus was worshipped as a hero at Pegae in Megaris.
  Fact 1.13: It was believed that Aegialeus's body had been conveyed from Thebes to Pegae.
  Fact 1.14: It was believed that Aegialeus's body had been buried at Pegae.

Retrieved items:
<item 1>
Cap of invisibility
In classical mythology, the Cap of Invisibility (Ἅϊδος κυνέην (H) aïdos kuneēn in Greek, lit. dog - skin of Hades) is a helmet or cap that can turn the wearer
invisible. It is also known as the Cap of Hades, Helm of Hades, or Helm of Darkness. Wearers of the cap in Greek myths include Athena, the goddess of wisdom,
the messenger god Hermes, and the hero Perseus. The Cap of Invisibility enables the user to become invisible to other supernatural entities, functioning much
like the cloud of mist that the gods surround themselves in to become undetectable.
</item 1>

<item 2>
Apollonian and Dionysian
Although the use of the concepts of the Apollonian and Dionysian is linked to Nietzsche's The Birth of Tragedy, the terms were used before him in German
culture. The poet Hölderlin spoke of them, while Winckelmann talked of Bacchus, the god of wine. Rudolf Steiner as well treated in depth of the Apollonian and
Dionysian (called ``Apollinisches und Dionysisches ''in German) and placed them in the general history and spiritual evolution of mankind.
</item 2>

<item 3>
Greeks
Notable Greek seafarers include people such as Pytheas of Marseilles, Scylax of Caryanda who sailed to Iberia and beyond, Nearchus, the 6th century merchant and
later monk Cosmas Indicopleustes (Cosmas who sailed to India) and the explorer of the Northwestern passage Juan de Fuca. In later times, the Romioi plied the
sea-lanes of the Mediterranean and controlled trade until an embargo imposed by the Roman Emperor on trade with the Caliphate opened the door for the later
Italian pre-eminence in trade.
</item 3>

<item 4>
Aegialeus (King of Argos)
Aegialeus was identified as one of the Epigoni, who avenged their fathers' disastrous attack on the city of Thebes by retaking the city, by both Pausanias and
Hellanikos. While his father was the only one of the Seven Against Thebes who did not die in the battle, Aegialeus was the only one of the leaders of the
Epigoni who was killed when they retook the city. Laodamas, the son of Eteocles, killed him at Glisas, and he was buried at Pagae in Megaris. Adrastus died of
grief after his son's death, and Diomedes, Adrastus' grandson by his daughter Deipyle, succeeded him. Aegialeus' son was Cyanippus, who took the throne
following the exile of Diomedes. He was worshipped as a hero at Pegae in Megaris, and it was believed that his body had been conveyed thither from Thebes and
been buried there
</item 4>

<item 5>
Aegean dispute
Several of the Aegean issues deal with the delimitation of both countries' zones of influence in the air and on the sea around their respective territories.
These issues owe their virulence to a geographical peculiarity of the Aegean sea and its territories. While the mainland coasts of Greece and Turkey bordering
the Aegean Sea on both sides represent roughly equal shares of its total coastline, the overwhelming number of the many Aegean islands belong to Greece. In
particular, there is a chain of Greek islands lined up along the Turkish west coast (Lesbos, Chios, Samos, and the Dodecanese islands), partly in very close
proximity to the mainland. Their existence blocks Turkey from extending any of its zones of influence beyond a few nautical miles off its coastline. As the
breadth of maritime and areal zones of influence, such as the territorial waters and national airspace, are measured from the nearest territory of the state in
question, including its islands, any possible extension of such zones would necessarily benefit Greece much more than Turkey proportionally.
</item 5>

<item 6>
Greeks
In Homer's Iliad, the names Danaans (or Danaoi: Δαναοί) and Argives (Argives: Αργείοι) are used to designate the Greek forces opposed to the Trojans. The myth
of Danaus, whose origin is Egypt, is a foundation legend of Argos. His daughters Danaides, were forced in Tartarus to carry a jug to fill a bathtub without a
bottom. This myth is connected with a task that can never be fulfilled (Sisyphos) and the name can be derived from the PIE root *danu: "river". There is not any
satisfactory theory on their origin. Some scholars connect Danaans with the Denyen, one of the groups of the sea peoples who attacked Egypt during the reign of
Ramesses III (1187-1156 BCE). The same inscription mentions the Weshesh who might have been the Achaeans. The Denyen seem to have been inhabitants of the city
Adana in Cilicia.
</item 6>

<item 7>
Jason and the Argonauts (1963 film)
Men from all over Greece compete for the honor. Because their ship is named the Argo after her builder, Argus (Laurence Naismith), the crew are dubbed the
Argonauts. Among them are Hercules (Nigel Green), Hylas (John Cairney), and Acastus (Gary Raymond), the son of Pelias, sent by his father to sabotage the
voyage.
</item 7>

<item 8>
Neck Amphora by Exekias (Berlin F 1720)
The Neck Amphora by Exekias ia a neck amphora in the black figure style by the Attic vase painter and potter Exekias. It is found in the possession of the
Antikensammlung Berlin under the inventory number "F 1720" and is on display in the Altes Museum. It depicts Herakles' battle with the Nemean lion on one side
and the sons of Theseus on the other (their earliest appearance in Athenian art). The amphora could only be restored for the first time almost a hundred and
fifty years after its original discovery due to negligence and political difficulties.
</item 8>

<item 9>
Aeson
During Jason's absence, Pelias intended to kill Aeson. However, Aeson committed suicide by drinking bull's blood. His wife killed herself as well, and Pelias
murdered their infant son Promachus.
</item 9>

<item 10>
Pyrrhic victory
"Pyrrhic victory" is named after King Pyrrhus of Epirus, whose army suffered irreplaceable casualties in defeating the Romans at the Battle of Heraclea in 280
BC and the Battle of Asculum in 279 BC, during the Pyrrhic War. After the latter battle, Plutarch relates in a report by Dionysius:
</item 10>

<item 11>
Hellenistic period
The Hellenistic period covers the period of ancient Greek (Hellenic) history and Mediterranean history between the death of Alexander the Great in 323 BC and
the emergence of the Roman Empire as signified by the Battle of Actium in 31 BC and the subsequent conquest of Ptolemaic Egypt the following year. At this time,
Greek cultural influence and power was at its peak in Europe, Africa and Asia, experiencing prosperity and progress in the arts, exploration, literature,
theatre, architecture, music, mathematics, philosophy, and science. For example, competitive public games took place, ideas in biology, and popular
entertainment in theaters. It is often considered a period of transition, sometimes even of decadence or degeneration, compared to the enlightenment of the
Greek Classical era. The Hellenistic period saw the rise of New Comedy, Alexandrian poetry, the Septuagint and the philosophies of Stoicism and Epicureanism.
Greek Science was advanced by the works of the mathematician Euclid and the polymath Archimedes. The religious sphere expanded to include new gods such as the
Greco-Egyptian Serapis, eastern deities such as Attis and Cybele and the Greek adoption of Buddhism.
</item 11>

<item 12>
Hieronymus of Cardia
He wrote a history of the Diadochi and their descendants, encompassing the period from the death of Alexander to the war with Pyrrhus (323–272 BC), which is one
of the chief authorities used by Diodorus Siculus (xviii.–xx.) and also by Plutarch in his life of Pyrrhus.
</item 12>

<item 13>
Dione (mythology)
Dione (; "Dios" "She-Zeus" or "dios" "divine one") is the name of four women in ancient Greek mythology, and one in the Phoenician religion described in the
"Sanchuniathon". "Dione" is translated as "Goddess", and given the same etymological derivation as the names "Zeus", "Diana", et al. Very little information
exists about these nymphs or goddesses, although at least one is described as beautiful and is sometimes associated with water or the sea. Perhaps this same one
was worshiped as a mother goddess who presided over the oracle at Dodona, Greece and was called the mother of Aphrodite.
</item 13>

<item 14>
Hellenistic period
The worship of dynastic ruler cults was also a feature of this period, most notably in Egypt, where the Ptolemies adopted earlier Pharaonic practice, and
established themselves as god-kings. These cults were usually associated with a specific temple in honor of the ruler such as the Ptolemaieia at Alexandria and
had their own festivals and theatrical performances. The setting up of ruler cults was more based on the systematized honors offered to the kings (sacrifice,
proskynesis, statues, altars, hymns) which put them on par with the gods (isotheism) than on actual belief of their divine nature. According to Peter Green,
these cults did not produce genuine belief of the divinity of rulers among the Greeks and Macedonians. The worship of Alexander was also popular, as in the long
lived cult at Erythrae and of course, at Alexandria, where his tomb was located.
</item 14>

<item 15>
Aegna
Aegna is an Estonian island in the Bay of Tallinn in the Baltic Sea. Administratively it is part of the city of Tallinn, the capital of Estonia and is a sub
district of the Kesklinn (City center) district.
</item 15>

<item 16>
Alcidice
Alcidice (Ancient Greek: Ἀλκιδίκη) was in Greek mythology the daughter of Aleus, king of Arcadia. She married Salmoneus, king of Elis and bore a daughter, Tyro.
After her death Salmoneus married Sidero.
</item 16>

<item 17>
Golden Fleece
In Greek mythology, the Golden Fleece (Greek: χρυσόμαλλον δέρας chrysómallon déras) is the fleece of the gold - haired winged ram, which was held in Colchis.
The fleece is a symbol of authority and kingship. It figures in the tale of the hero Jason and his crew of Argonauts, who set out on a quest for the fleece by
order of King Pelias, in order to place Jason rightfully on the throne of Iolcus in Thessaly. Through the help of Medea, they acquire the Golden Fleece. The
story is of great antiquity and was current in the time of Homer (eighth century BC). It survives in various forms, among which the details vary.
</item 17>

<item 18>
Ancient Egyptian deities
The first written evidence of deities in Egypt comes from the Early Dynastic Period (c. 3100–2686 BC). Deities must have emerged sometime in the preceding
Predynastic Period (before 3100 BC) and grown out of prehistoric religious beliefs. Predynastic artwork depicts a variety of animal and human figures. Some of
these images, such as stars and cattle, are reminiscent of important features of Egyptian religion in later times, but in most cases there is not enough
evidence to say whether the images are connected with deities. As  Egyptian society grew more sophisticated, clearer signs of religious activity appeared. The
earliest known temples appeared in the last centuries of the predynastic era, along with images that resemble the iconographies of known deities: the falcon
that represents Horus and several other gods, the crossed arrows that stand for Neith, and the enigmatic "Set animal" that represents Set.
</item 18>

<item 19>
Virgil
In the Middle Ages, Virgil's reputation was such that it inspired legends associating him with magic and prophecy. From at least the 3rd century, Christian
thinkers interpreted Eclogues 4, which describes the birth of a boy ushering in a golden age, as a prediction of Jesus' birth. As such, Virgil came to be seen
on a similar level as the Hebrew prophets of the Bible as one who had heralded Christianity.
</item 19>

<item 20>
Epigoni
In Greek mythology, Epigoni (; from , meaning "offspring") are the sons of the Argive heroes who had fought and been killed in the first Theban war, the subject
of the "Thebaid", in which Polynices and six allies (the Seven Against Thebes) attacked Thebes because Polynices' brother, Eteocles, refused to give up the
throne as promised. The second Theban war, also called the war of the Epigoni, occurred ten years later, when the Epigoni, wishing to avenge the death of their
fathers, attacked Thebes.
</item 20>
=== END ITEM id=2e75f603004388b2 ===
