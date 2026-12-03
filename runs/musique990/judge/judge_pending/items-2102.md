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

This file has 2 items.

=== ITEM id=570d9855f3aed08c ===
Gold sentences and facts:
Sentence 0: Ma Thanegi records that the first use of the name 'Mranma' for the country is to be found on a 3 feet (91 cm) high stone inscription dated 597 ME (Traditional Burmese calendar) or 1235 CE. The stone is from the reign of Kyaswa, (1234 - 1250) son of King Htilominlo (Nadaungmya), Bagan. It is written in early Burmese script. Although the middle of the front side of this stone is damaged, the first line of the better - protected reverse side clearly shows မြန်မာပြည် (``Mranma kingdom ''). The inscription is known as the 'Yadana Kon Htan Inscription'. At present it is in Bagan recorded as stone number 43 in the Archaeological Department's collection.
  Fact 0.0: Ma Thanegi records that the first use of the name 'Mranma' for the country is found on a 3 feet (91 cm) high stone inscription.
  Fact 0.1: The stone inscription is dated 597 ME (Traditional Burmese calendar), or 1235 CE.
  Fact 0.2: The stone is from the reign of Kyaswa (1234-1250).
  Fact 0.3: Kyaswa was the son of King Htilominlo (Nadaungmya) of Bagan.
  Fact 0.4: The stone is written in early Burmese script.
  Fact 0.5: The middle of the front side of the stone is damaged.
  Fact 0.6: The first line of the better-protected reverse side clearly shows မြန်မာပြည် ('Mranma kingdom').
  Fact 0.7: The inscription is known as the 'Yadana Kon Htan Inscription'.
  Fact 0.8: At present the stone is in Bagan.
  Fact 0.9: The stone is recorded as stone number 43 in the Archaeological Department's collection.
Sentence 1: Of the 47 AFC member associations, a total of 44 teams entered the competition. The final tournament hosts Thailand decided to participate in qualification despite having automatically qualified for the final tournament.
  Fact 1.0: Of the 47 AFC member associations, a total of 44 teams entered the competition.
  Fact 1.1: The final tournament hosts Thailand decided to participate in qualification.
  Fact 1.2: Thailand decided to participate in qualification despite having automatically qualified for the final tournament.
Sentence 2: Myanmar (also known as Burma) is the northwestern-most country of mainland Southeast Asia, bordering China, India, Bangladesh, Thailand and Laos. It lies along the Indian and Eurasian Plates, to the southeast of the Himalayas. To its west is the Bay of Bengal and to its south is the Andaman Sea. It is strategically located near major Indian Ocean shipping lanes.
  Fact 2.0: Myanmar (also known as Burma) is the northwestern-most country of mainland Southeast Asia.
  Fact 2.1: Myanmar borders China, India, Bangladesh, Thailand and Laos.
  Fact 2.2: Myanmar lies along the Indian and Eurasian Plates.
  Fact 2.3: Myanmar lies to the southeast of the Himalayas.
  Fact 2.4: To the west of Myanmar is the Bay of Bengal.
  Fact 2.5: To the south of Myanmar is the Andaman Sea.
  Fact 2.6: Myanmar is strategically located near major Indian Ocean shipping lanes.
Sentence 3: A Don is a village in south-eastern Laos near the border with Vietnam. It is located in Kaleum District in Sekong Province.
  Fact 3.0: A Don is a village in south-eastern Laos.
  Fact 3.1: A Don is near the border with Vietnam.
  Fact 3.2: A Don is located in Kaleum District.
  Fact 3.3: A Don is located in Sekong Province.

Retrieved items:
<item 1>
Myanmar
The educational system of Myanmar is operated by the government agency, the Ministry of Education. The education system is based on the United Kingdom's system
due to nearly a century of British and Christian presences in Myanmar. Nearly all schools are government-operated, but there has been a recent increase in
privately funded English language schools. Schooling is compulsory until the end of elementary school, approximately about 9 years old, while the compulsory
schooling age is 15 or 16 at international level.
</item 1>

<item 2>
Pacific War
The official policy of the U.S. Government is that Thailand was not an ally of the Axis, and that the United States was not at war with Thailand. The policy of
the U.S. Government ever since 1945 has been to treat Thailand not as a former enemy, but rather as a country which had been forced into certain actions by
Japanese blackmail, before being occupied by Japanese troops. Thailand has been treated by the United States in the same way as such other Axis-occupied
countries as Belgium, Czechoslovakia, Denmark, Greece, Norway, Poland, and the Netherlands.
</item 2>

<item 3>
2014 Thai League Cup
The Thai League Cup is a knock-out football tournament played in Thai sport. Some games are played as a single match, others are played as two-legged contests.
The 2014 Thai League Cup kicked off on 1 February 2014 with the Bangkok & field regional qualifiers. The Thai League Cup has been readmitted back into Thai
football after a 10-year absence. The Thai League Cup is sponsored by Toyota thus naming it Toyota League Cup. The prize money for this prestigious award is
said to be around 5 million baht and the runners-up will be netting 1 million baht.
</item 3>

<item 4>
Myanmar
For most of its independent years, the country has been engrossed in rampant ethnic strife and Burma's myriad ethnic groups have been involved in one of the
world's longest-running ongoing civil wars. During this time, the United Nations and several other organisations have reported consistent and systematic human
rights violations in the country. In 2011, the military junta was officially dissolved following a 2010 general election, and a nominally civilian government
was installed. While former military leaders still wield enormous power in the country, Burmese Military have taken steps toward relinquishing control of the
government. This, along with the release of Aung San Suu Kyi and political prisoners, has improved the country's human rights record and foreign relations, and
has led to the easing of trade and other economic sanctions. There is, however, continuing criticism of the government's treatment of the Muslim Rohingya
minority and its poor response to the religious clashes. In the landmark 2015 election, Aung San Suu Kyi's party won a majority in both houses, ending military
rule.
</item 4>

<item 5>
2018 Commonwealth Games
More than 4,400 athletes including 300 para-athletes from 71 Commonwealth Games Associations took part in the event. The Gambia which withdrew its membership
from the Commonwealth of Nations and Commonwealth Games Federation in 2013, was readmitted on 31 March 2018 and participated in the event. With 275 sets of
medals, the games featured 19 Commonwealth sports, including beach volleyball, para triathlon and women's rugby sevens. These sporting events took place at 14
venues in the host city, two venues in Brisbane and one venue each in Cairns and Townsville.
</item 5>

<item 6>
Myanmar
The impact of the post-election reforms has been observed in numerous areas, including ASEAN's approval of Myanmar's bid for the position of ASEAN chair in
2014; the visit by United States Secretary of State Hillary Clinton in December 2011 for the encouragement of further progress, which was the first visit by a
Secretary of State in more than fifty years, during which Clinton met with the Burmese president and former military commander Thein Sein, as well as opposition
leader Aung San Suu Kyi; and the participation of Aung San Suu Kyi's National League for Democracy (NLD) party in the 2012 by-elections, facilitated by the
government's abolition of the laws that previously barred the NLD. As of July 2013, about 100 political prisoners remain imprisoned, while conflict between the
Burmese Army and local insurgent groups continues.
</item 6>

<item 7>
British Togoland
Following the Second World War, the political status of British Togoland changed – it became a United Nations Trust Territory, although still administered by
the United Kingdom. During the decolonization of Africa, a plebiscite was organised in British Togoland in May 1956 to decide the future of the territory. A
majority of voters taking part voted to merge the territory with the neighbouring Gold Coast, a British Crown colony.
</item 7>

<item 8>
Thailand
Thailand (/ ˈtaɪlænd / TY - land), officially the Kingdom of Thailand and formerly known as Siam (until 1939 and again from 1946 to 1948), is a country at the
centre of the Indochinese peninsula in Southeast Asia. It is bordered to the north by Myanmar and Laos, to the east by Laos and Cambodia, to the south by the
Gulf of Thailand and Malaysia, and to the west by the Andaman Sea and the southern extremity of Myanmar. Its maritime boundaries include Vietnam in the Gulf of
Thailand to the southeast, and Indonesia and India on the Andaman Sea to the southwest. The capital and largest city is Bangkok. With around 69 million people,
Thailand is the 20th-most - populous country in the world.
</item 8>

<item 9>
British Empire
Burma, which had been administered as part of the British Raj, and Sri Lanka gained their independence the following year in 1948. India, Pakistan and Sri Lanka
became members of the Commonwealth, while Burma chose not to join.
</item 9>

<item 10>
Myanmar
The most common way for travellers to enter the country seems to be by air. According to the website Lonely Planet, getting into Myanmar is problematic: "No bus
or train service connects Myanmar with another country, nor can you travel by car or motorcycle across the border – you must walk across.", and states that, "It
is not possible for foreigners to go to/from Myanmar by sea or river." There are a small number of border crossings that allow the passage of private vehicles,
such as the border between Ruili (China) to Mu-se, the border between Htee Kee (Myanmar) and Ban Phu Nam Ron (Thailand) (the most direct border between Dawei
and Kanchanaburi), and the border between Myawaddy (Myanmar) and Mae Sot (Thailand). At least one tourist company has successfully run commercial overland
routes through these borders since 2013. "From Mae Sai (Thailand) you can cross to Tachileik, but can only go as far as Kengtung. Those in Thailand on a visa
run can cross to Kawthaung but cannot venture farther into Myanmar."
</item 10>

<item 11>
First Anglo-Burmese War
The First Anglo-Burmese War, also known as the First Burma War, (Burmese: ပထမ အင်္ဂလိပ် မြန်မာ စစ်; [pətʰəma̰ ɪ́ɴɡəleiʔ mjəmà sɪʔ]; 5 March 1824 – 24 February
1826) was the first of three wars fought between the British and Burmese empires in the 19th century. The war, which began primarily over the control of
Northeastern India, ended in a decisive British victory, giving the British total control of Assam, Manipur, Cachar and Jaintia as well as Arakan Province and
Tenasserim. The Burmese were also forced to pay an indemnity of one million pounds sterling, and sign a commercial treaty.This war was the longest and most
expensive war in British Indian history.
</item 11>

<item 12>
Partition of Bengal (1905)
Due to these political protests, the two parts of Bengal were reunited on 12 December 1911. A new partition which divided the province on linguistic, rather
than religious grounds followed, with the Hindi, Oriya and Assamese areas separated to form separate administrative units: Bihar and Orissa Province was created
to the west, and Assam Province to the east. The administrative capital of British India was moved from Calcutta to New Delhi as well.
</item 12>

<item 13>
History of Indian football
Football was introduced to India by British soldiers in the mid-nineteenth century. It spread because of the efforts of Nagendra Prasad Sarbadhikari. In 1888
the Durand Cup was founded by then India's Foreign Secretary, Mortimer Durand at Simla, India. The Durand Cup is the third oldest football competition behind
the FA Cup and the Scottish Cup. It was initiated, as a recreation for British troops stationed in India. Royal Scots Fusiliers won the first edition of the cup
by beating Highland Light Infantry 2 -- 1 in the Final. In 1893 the IFA Shield was founded as the fourth oldest trophy in the world. Calcutta, then capital of
British India, soon became the hub of Indian football. Sarada FC was the oldest Indian football club.
</item 13>

<item 14>
Myanmar
Myanmar (myan-MAR i/miɑːnˈmɑːr/ mee-ahn-MAR, /miˈɛnmɑːr/ mee-EN-mar or /maɪˈænmɑːr/ my-AN-mar (also with the stress on first syllable); Burmese pronunciation:
[mjəmà]),[nb 1] officially the Republic of the Union of Myanmar and also known as Burma, is a sovereign state in Southeast Asia bordered by Bangladesh, India,
China, Laos and Thailand. One-third of Myanmar's total perimeter of 1,930 km (1,200 miles) forms an uninterrupted coastline along the Bay of Bengal and the
Andaman Sea. The country's 2014 census revealed a much lower population than expected, with 51 million people recorded. Myanmar is 676,578 square kilometres
(261,227 sq mi) in size. Its capital city is Naypyidaw and its largest city is Yangon (Rangoon).
</item 14>

<item 15>
Mohinga
Mohinga (, ) is a rice noodle and fish soup from Myanmar and is an essential part of Burmese cuisine. It is considered by many to be the national dish of
Myanmar. It is readily available in most parts of the country. In major cities, street hawkers and roadside stalls sell dozens of dishes of mohinga to the
locals and passers-by. Usually eaten for breakfast, today the dish is being consumed more and more throughout the day.
</item 15>

<item 16>
ISO 3166-2:BT
ISO 3166-2:BT is the entry for Bhutan in ISO 3166-2, part of the ISO 3166 standard published by the International Organization for Standardization (ISO), which
defines codes for the names of the principal subdivisions (e.g., provinces or states) of all countries coded in ISO 3166-1.
</item 16>

<item 17>
Territory of Papua
In 1949, the Territory and the Territory of New Guinea were established in an administrative union by the name of the Territory of Papua and New Guinea. That
administrative union was renamed as Papua New Guinea in 1971. Notwithstanding that it was part of an administrative union, the Territory of Papua at all times
retained a distinct legal status and identity; it was a Possession of the Crown whereas the Territory of New Guinea was initially a League of Nations mandate
territory and subsequently a United Nations trust territory. This important legal and political distinction remained until the advent of the Independent State
of Papua New Guinea in 1975.
</item 17>

<item 18>
Minhla, Bago
Minhla is a town and seat of Minhla Township, Tharrawaddy District, in the Bago Region of southern-central Myanmar. It lies approximately 20 kilometres south of
Okpho off National Highway 2. It is located roughly 155 kilometres north of Yangon. Its population in 1908 was 2553. Minhla was occupied during the Third
Anglo-Burmese War.
</item 18>

<item 19>
2008 Summer Olympics torch relay
Thailand: The April 18 relay through Bangkok was the Olympic flame's first visit to Thailand. The relay covered just over 10 km, and included Bangkok's
Chinatown. The torch was carried past Democracy Monument, Chitralada Palace and a number of other city landmarks. M.R. Narisa Chakrabongse, Green World
Foundation (GWF) chairwoman, withdrew from the torch-running ceremony, protesting against China's actions in Tibet. Several hundred protesters were present,
along with Olympic supporters. Thai authorities threatened to arrest foreign protesters and ban them from future entry into Thailand. A coalition of Thai human
rights groups announced that it would organise a "small demonstration" during the relay, and several hundred people did indeed take part in protests, facing
Beijing supporters. Intended torchbearer Mom Rajawongse Narissara Chakrabongse boycotted the relay, to protest against China's actions in Tibet. In Bangkok,
students told the media that the Chinese Embassy provided them with transportation and gave them shirts to wear.
</item 19>

<item 20>
Names of Myanmar
The official English name was changed by the country's government from the ``Union of Burma ''to the`` Union of Myanmar'' in 1989, and still later to the
``Republic of the Union of Myanmar '', which since then has been the subject of controversies and mixed incidences of adoption.
</item 20>

<item 21>
Father of the Nation
In postcolonial Africa, "father of the nation" was a title used by many leaders both to refer to their role in the independence movement as a source of
legitimacy, and to use paternalist symbolism as a source of continued popularity. On Joseph Stalin's seventieth birthday in 1949, he was bestowed with the title
"Father of Nations" for his establishment of "people's democracies" in countries occupied by the USSR after World War II.The title "Father of the Nation" is
sometimes politically contested. The 1972 Constitution of Bangladesh declared Sheikh Mujibur Rahman to be "father of the nation". The BNP government removed
this in 2004, to the protests of the oppostition Awami League, led by Rahman's daughter Sheikh Hasina. A motion in the Parliament of Slovakia to proclaim
controversial pre-war leader Andrej Hlinka "father of the nation" barely failed in September 2007.
</item 21>

<item 22>
Names of Myanmar
Ma Thanegi records that the first use of the name 'Mranma' for the country is to be found on a 3 feet (91 cm) high stone inscription dated 597 ME (Traditional
Burmese calendar) or 1235 CE. The stone is from the reign of Kyaswa, (1234 - 1250) son of King Htilominlo (Nadaungmya), Bagan. It is written in early Burmese
script. Although the middle of the front side of this stone is damaged, the first line of the better - protected reverse side clearly shows မြန်မာပြည် (``Mranma
kingdom ''). The inscription is known as the 'Yadana Kon Htan Inscription'. At present it is in Bagan recorded as stone number 43 in the Archaeological
Department's collection.
</item 22>

<item 23>
Myanmar
The dynasty regrouped and defeated the Portuguese in 1613 and Siam in 1614. It restored a smaller, more manageable kingdom, encompassing Lower Myanmar, Upper
Myanmar, Shan states, Lan Na and upper Tenasserim. The Restored Toungoo kings created a legal and political framework whose basic features would continue well
into the 19th century. The crown completely replaced the hereditary chieftainships with appointed governorships in the entire Irrawaddy valley, and greatly
reduced the hereditary rights of Shan chiefs. Its trade and secular administrative reforms built a prosperous economy for more than 80 years. From the 1720s
onward, the kingdom was beset with repeated Meithei raids into Upper Myanmar and a nagging rebellion in Lan Na. In 1740, the Mon of Lower Myanmar founded the
Restored Hanthawaddy Kingdom. Hanthawaddy forces sacked Ava in 1752, ending the 266-year-old Toungoo Dynasty.
</item 23>

<item 24>
Myanmar
The Rohingya people have consistently faced human rights abuses by the Burmese regime that has refused to acknowledge them as Burmese citizens (despite some of
them having lived in Burma for over three generations)—the Rohingya have been denied Burmese citizenship since the enactment of a 1982 citizenship law. The law
created three categories of citizenship: citizenship, associate citizenship, and naturalised citizenship. Citizenship is given to those who belong to one of the
national races such as Kachin, Kayah (Karenni), Karen, Chin, Burman, Mon, Rakhine, Shan, Kaman, or Zerbadee. Associate citizenship is given to those who cannot
prove their ancestors settled in Myanmar before 1823, but can prove they have one grandparent, or pre-1823 ancestor, who was a citizen of another country, as
well as people who applied for citizenship in 1948 and qualified then by those laws. Naturalized citizenship is only given to those who have at least one parent
with one of these types of Burmese citizenship or can provide "conclusive evidence" that their parents entered and resided in Burma prior to independence in
1948.
</item 24>

<item 25>
First Anglo-Burmese War
Fifteen thousand European and Indian soldiers died, together with an unknown number of Burmese military and civilian casualties. The high cost of the campaign
to the British, 5–13 million pounds sterling (£413 million – £1.07 billion as of 2018), contributed to a severe economic crisis in British India which cost the
East India Company its remaining privileges.For the Burmese Empire, it was the beginning of the end of their independence. The Third Burmese Empire, for a brief
time the terror of British India, was crippled and no longer a threat to the eastern frontier of British India. The Burmese would be crushed for years to come
by repaying the heavy indemnity of one million pounds (then US$5 million), a large sum at that time. The British would wage two more wars against a
much-weakened Burma, and swallow up the entire country by 1885.
</item 25>

<item 26>
East Timor
Democratic Republic of Timor - Leste Repúblika Demokrátika Timór Lorosa'e (Tetum) República Democrática de Timor - Leste (Portuguese) Flag Coat of arms Motto:
Unidade, Acção, Progresso (Portuguese) Unidade, Asaun, Progresu (Tetum) (English: ``Unity, Action, Progress '') Anthem: Pátria (Portuguese) (English:``
Fatherland'') Capital and largest city Dili 8 ° 20 ′ S 125 ° 20 ′ E ﻿ / ﻿ 8.34 ° S 125.34 ° E ﻿ / - 8.34; 125.34 Coordinates: 8 ° 20 ′ S 125 ° 20 ′ E ﻿ / ﻿ 8.34
° S 125.34 ° E ﻿ / - 8.34; 125.
</item 26>

<item 27>
Myanmar
In English, the country is popularly known as either "Burma" or "Myanmar" i/ˈmjɑːnˌmɑːr/. Both these names are derived from the name of the majority Burmese
Bamar ethnic group. Myanmar is considered to be the literary form of the name of the group, while Burma is derived from "Bamar", the colloquial form of the
group's name. Depending on the register used, the pronunciation would be Bama (pronounced: [bəmà]) or Myamah (pronounced: [mjəmà]). The name Burma has been in
use in English since the 18th century.
</item 27>

<item 28>
Myanmar
The Burmese regime has attempted to forcibly expel Rohingya and bring in non-Rohingyas to replace them—this policy has resulted in the expulsion of
approximately half of the 800,000 Rohingya from Burma, while the Rohingya people have been described as "among the world's least wanted" and "one of the world's
most persecuted minorities." But the origin of ‘most persecuted minority’ statement is unclear.
</item 28>

<item 29>
2018 Asia Cup
Originally, the tournament was scheduled to be played in India. It was moved to the United Arab Emirates, following ongoing political tensions between India and
Pakistan.
</item 29>

<item 30>
Indian National Army
Under Bose's leadership, the INA drew ex-prisoners and thousands of civilian volunteers from the Indian expatriate population in Malaya (present - day Malaysia)
and Burma. This second INA fought along with the Imperial Japanese Army against the British and Commonwealth forces in the campaigns in Burma, in Imphal and at
Kohima, and later against the successful Burma Campaign of the Allies.
</item 30>

<item 31>
2026 FIFA World Cup
The FIFA Council went back and forth between 2013 and 2017 on limitations within hosting rotation based on the continental confederations. Originally, it was
set that bids to be host would not be allowed from countries belonging to confederations that hosted the two preceding tournaments. It was temporarily changed
to only prohibit countries belonging to the confederation that hosted the previous World Cup from bidding to host the following tournament, before the rule was
changed back to its prior state of two World Cups. However, the FIFA Council did make an exception to potentially grant eligibility to member associations of
the confederation of the second - to - last host of the FIFA World Cup in the event that none of the received bids fulfill the strict technical and financial
requirements. In March 2017, FIFA president Gianni Infantino confirmed that ``Europe (UEFA) and Asia (AFC) are excluded from the bidding following the selection
of Russia and Qatar in 2018 and 2022 respectively.
</item 31>

<item 32>
ISO 3166-2:BN
ISO 3166-2:BN is the entry for Brunei in ISO 3166-2, part of the ISO 3166 standard published by the International Organization for Standardization (ISO), which
defines codes for the names of the principal subdivisions (e.g., provinces or states) of all countries coded in ISO 3166-1.
</item 32>

<item 33>
Hero World Challenge
Hero World Challenge Tournament information Location The Bahamas Established 2000 Course (s) Albany, New Providence (2015 -- 17) Isleworth Golf & Country Club
(2014) Sherwood Country Club (Dec 2000 -- 13) Greyhawk Golf Club (Jan 2000) Par 72 Length 7,302 yards (6,677 m) Tour (s) PGA Tour (unofficial event) Format
Stroke play Prize fund $3,500,000 Month played December Tournament record score Aggregate 262 Jordan Spieth (2014) To par − 26 Jordan Spieth (2014) Current
champion Rickie Fowler
</item 33>

<item 34>
Pacific War
The Axis states which assisted Japan included the authoritarian government of Thailand in World War II, which quickly formed a temporary alliance with the
Japanese in 1941, as the Japanese forces were already invading the peninsula of southern Thailand. The Phayap Army sent troops to invade and occupy northeastern
Burma, which was former Thai territory that had been annexed by Britain much earlier. Also involved were the Japanese puppet states of Manchukuo and Mengjiang
(consisting of most of Manchuria and parts of Inner Mongolia respectively), and the collaborationist Wang Jingwei regime (which controlled the coastal regions
of China).
</item 34>

<item 35>
Thailand
Thailand (/ ˈtaɪlænd / TY - land), officially the Kingdom of Thailand and formerly known as Siam, is a country at the center of the Southeast Asian Indochinese
peninsula composed of 76 provinces. At 513,120 km (198,120 sq mi) and over 68 million people, Thailand is the world's 50th largest country by total area and the
21st-most - populous country. The capital and largest city is Bangkok, a special administrative area. Thailand is bordered to the north by Myanmar and Laos, to
the east by Laos and Cambodia, to the south by the Gulf of Thailand and Malaysia, and to the west by the Andaman Sea and the southern extremity of Myanmar. Its
maritime boundaries include Vietnam in the Gulf of Thailand to the southeast, and Indonesia and India on the Andaman Sea to the southwest. Although nominally a
constitutional monarchy and parliamentary democracy, the most recent coup in 2014 established a de facto military dictatorship.
</item 35>

<item 36>
Myanmar
Myanmar is divided into seven states (ပြည်နယ်) and seven regions (တိုင်းဒေသကြီး), formerly called divisions. Regions are predominantly Bamar (that is, mainly
inhabited by the dominant ethnic group). States, in essence, are regions that are home to particular ethnic minorities. The administrative divisions are further
subdivided into districts, which are further subdivided into townships, wards, and villages.
</item 36>

<item 37>
Brunei
Brunei ( ), officially the Nation of Brunei, the Abode of Peace (, Jawi: ), is a country located on the north coast of the island of Borneo in Southeast Asia.
Apart from its coastline with the South China Sea, the country is completely surrounded by the Malaysian state of Sarawak. It is separated into two parts by the
Sarawak district of Limbang. Brunei is the only sovereign state completely on the island of Borneo; the remainder of the island's territory is divided between
the nations of Malaysia and Indonesia. Brunei's population was in .
</item 37>

<item 38>
Geography of Myanmar
Myanmar (also known as Burma) is the northwestern-most country of mainland Southeast Asia, bordering China, India, Bangladesh, Thailand and Laos. It lies along
the Indian and Eurasian Plates, to the southeast of the Himalayas. To its west is the Bay of Bengal and to its south is the Andaman Sea. It is strategically
located near major Indian Ocean shipping lanes.
</item 38>

<item 39>
Myanmar
Myanmar has received extensive military aid from China in the past Myanmar has been a member of ASEAN since 1997. Though it gave up its turn to hold the ASEAN
chair and host the ASEAN Summit in 2006, it chaired the forum and hosted the summit in 2014. In November 2008, Myanmar's political situation with neighbouring
Bangladesh became tense as they began searching for natural gas in a disputed block of the Bay of Bengal. Controversy surrounding the Rohingya population also
remains an issue between Bangladesh and Myanmar.
</item 39>

<item 40>
Myanmar
Under British administration, Myanmar was the second-wealthiest country in South-East Asia. It had been the world's largest exporter of rice. Myanmar also had a
wealth of natural and labour resources. British Burma began exporting crude oil in 1853, making it one of the earliest petroleum producers in the world. It
produced 75% of the world's teak and had a highly literate population. The wealth was however, mainly concentrated in the hands of Europeans. In 1930s,
agricultural production fell dramatically as international rice prices declined, and did not recover for several decades.
</item 40>

<item 41>
Cricket World Cup
Sri Lanka as a co-host of the 1996 Cricket World Cup was the first host to win the tournament though the final was held in Pakistan. India won in 2011 as host
and was the first team to win in a final played in their own country. Australia repeated the feat in 2015. England is the only other host to have made the
final, in 1979. Other countries which have achieved or equalled their best World Cup results while co-hosting the tournament are New Zealand as finalists in
2015; Zimbabwe who reached the Super Six in 2003; and Kenya as semi-finalists in 2003. In 1987, co-hosts India and Pakistan both reached the semi-finals, but
were eliminated by Australia and England respectively. Australia in 1992, England in 1999, South Africa in 2003, and Bangladesh in 2011 have been the host teams
that were eliminated in the first round.
</item 41>

<item 42>
Khong Island
Khong Island or Don Khong is the largest island and the seat of administration in the Si Phan Don riverine archipelago located in the Mekong River, Khong
District, Champasak Province, southern Laos.
</item 42>

<item 43>
A Don
A Don is a village in south-eastern Laos near the border with Vietnam. It is located in Kaleum District in Sekong Province.
</item 43>

<item 44>
Burundi
Burundi (, ), officially the Republic of Burundi (, ; , or ), is a landlocked country amid the African Great Lakes region where East and Central Africa
converge. It is bordered by Rwanda to the north, Tanzania to the east and southeast, and the Democratic Republic of the Congo to the west; Lake Tanganyika lies
along its southwestern border. The capital is Gitega, having moved from Bujumbura in February 2019.
</item 44>

<item 45>
List of Ramon Magsaysay Award winners
Year Recipient Nationality or Base Country Pandurang Shastri Athavale India 2001 Oung Chanthol Cambodia 2001 Dita Indah Sari Indonesia 2002 Sandeep Pandey India
2003 Aniceto Guterres Lopes Timor - Leste Benjamin Abadiano Philippines 2005 Hye - Ran Yoon South Korea 2006 Arvind Kejriwal India 2007 Chen Guangcheng China
2007 Chung To United States in Hong Kong 2008 Ananda Galappatti Sri Lanka 2009 Ka Hsaw Wa Burma 2011 Nileema Mishra India 2012 Ambrosius Ruwindrijarto Indonesia
2014 Randy Halasan Philippines 2015 Sanjiv Chaturvedi India 2016 Thodur Madabusi Krishna India
</item 45>

<item 46>
Myanmar
In 1988, unrest over economic mismanagement and political oppression by the government led to widespread pro-democracy demonstrations throughout the country
known as the 8888 Uprising. Security forces killed thousands of demonstrators, and General Saw Maung staged a coup d'état and formed the State Law and Order
Restoration Council (SLORC). In 1989, SLORC declared martial law after widespread protests. The military government finalised plans for People's Assembly
elections on 31 May 1989. SLORC changed the country's official English name from the "Socialist Republic of the Union of Burma" to the "Union of Myanmar" in
1989.
</item 46>

<item 47>
British Raj
This system of governance was instituted on 28 June 1858, when, after the Indian Rebellion of 1857, the rule of the British East India Company was transferred
to the Crown in the person of Queen Victoria (who, in 1876, was proclaimed Empress of India). It lasted until 1947, when Britain ′ s Indian Empire was
partitioned into two sovereign dominion states: the Dominion of India (later the Republic of India) and the Dominion of Pakistan (later the Islamic Republic of
Pakistan, the eastern part of which, still later, became the People's Republic of Bangladesh). At the inception of the Raj in 1858, Lower Burma was already a
part of British India; Upper Burma was added in 1886, and the resulting union, Burma, was administered as an autonomous province until 1937, when it became a
separate British colony, gaining its own independence in 1948.
</item 47>

<item 48>
Embassy of the Philippines, Bandar Seri Begawan
The Embassy of the Philippines in Bandar Seri Begawan is the diplomatic mission of the Republic of the Philippines to the Sultanate of Brunei. Opened in 1984
after Brunei gained independence from the United Kingdom, it is currently located in the Diplomatic Enclave of Bandar Seri Begawan, behind the offices of the
country's Ministry of Culture, Youth and Sports.
</item 48>

<item 49>
Alexander Aris
Alexander Aris Myint San Aung (, ; born 12 April 1973) is an English civil rights activist. Alexander Aris is the elder son of Aung San Suu Kyi and Michael
Aris. He is also a grandson of Aung San, who achieved the Independence Of Myanmar (although he was assassinated in 1947, one year before the Independence)
</item 49>

<item 50>
2020 AFC U-23 Championship qualification
Of the 47 AFC member associations, a total of 44 teams entered the competition. The final tournament hosts Thailand decided to participate in qualification
despite having automatically qualified for the final tournament.
</item 50>
=== END ITEM id=570d9855f3aed08c ===

=== ITEM id=313a2aa3dbd5e799 ===
Gold sentences and facts:
Sentence 0: In March's Super Tuesday, Kerry won decisive victories in the California, Connecticut, Georgia, Maryland, Massachusetts, New York, Ohio, and Rhode Island primaries and the Minnesota caucuses. Dean, despite having withdrawn from the race two weeks earlier, won his home state of Vermont. Edwards finished only slightly behind Kerry in Georgia, but, failing to win a single state other than South Carolina, chose to withdraw from the presidential race. Sharpton followed suit a couple weeks later. Kuninch did not leave the race officially until July.
  Fact 0.0: Kerry won decisive victories in the California, Connecticut, Georgia, Maryland, Massachusetts, New York, Ohio, and Rhode Island primaries in March's Super Tuesday.
  Fact 0.1: Kerry won decisive victories in the Minnesota caucuses in March's Super Tuesday.
Sentence 1: Fort Hill, also known as the John C. Calhoun Mansion and Library, is a National Historic Landmark on the Clemson University campus in Clemson, South Carolina. The house is significant as the home from 1825-50 of John C. Calhoun, a leading national politician of the period, and is now a museum and library maintained in his memory.
  Fact 1.0: Dean withdrew from the race two weeks before Super Tuesday.
  Fact 1.1: Dean won his home state of Vermont.
  Fact 1.2: Vermont is Dean's home state.
Sentence 2: WSFN (790 AM) is a sports radio station in Brunswick, Georgia. WSFN programming is simulcast on WFNS 1350 AM and W279BC 103.7 FM. Southern Media Interactive LLC also owns WSEG at Savannah and WFNS at Blackshear.
  Fact 2.0: Edwards finished only slightly behind Kerry in Georgia.
  Fact 2.1: Edwards failed to win a single state other than South Carolina.
  Fact 2.2: Edwards chose to withdraw from the presidential race.
Sentence 3: College comparison Clemson University University of South Carolina Location Clemson Columbia Students 23,406 34,618 School colors Clemson Orange and Regalia Garnet and Black Nickname Tigers Gamecocks Mascot The Tiger and The Tiger Cub Cocky National Championships 5 10
  Fact 3.0: Sharpton followed Edwards in withdrawing from the presidential race a couple weeks later.
  Fact 3.1: Kuninch did not leave the race officially until July.

Retrieved items:
<item 1>
Pennsylvania State University
The Pennsylvania State University (commonly referred to as Penn State or PSU) is a state - related, land - grant, doctoral university with campuses and
facilities throughout Pennsylvania. Founded in 1855, the university has a stated threefold mission of teaching, research, and public service. Its instructional
mission includes undergraduate, graduate, professional and continuing education offered through resident instruction and online delivery. Its University Park
campus, the flagship campus, lies within the Borough of State College and College Township. It has two law schools: Penn State Law, on the school's University
Park campus, and Dickinson Law, located in Carlisle, 90 miles south of State College. The College of Medicine is located in Hershey. Penn State has another 19
commonwealth campuses and 5 special mission campuses located across the state. Penn State has been labeled one of the ``Public Ivies, ''a publicly funded
university considered as providing a quality of education comparable to those of the Ivy League.
</item 1>

<item 2>
Doug Williams (quarterback)
Douglas Lee Williams (born August 9, 1955) is a former American football quarterback and former head coach of the Grambling State Tigers football team. Williams
is known for his remarkable performance with the Washington Redskins in Super Bowl XXII against the Denver Broncos. Williams, who was named the Super Bowl MVP,
passed for a Super Bowl record 340 yards and four touchdowns, with one interception. He was the first African - American starting quarterback to win a Super
Bowl. Williams also became the first player in Super Bowl history to pass for four touchdowns in a single quarter, and four in a half. Williams is now a team
executive for the Redskins, being hired for that role in 2014.
</item 2>

<item 3>
Wellington High School (Texas)
Wellington High School is a public high school located in the city of Wellington, Texas, in Collingsworth County, United States and classified as a 2A school by
the UIL. It is a part of the Wellington Independent School District located in south central Collingsworth County. In 2015, the school was rated "Met Standard"
by the Texas Education Agency.
</item 3>

<item 4>
WSFN
WSFN (790 AM) is a sports radio station in Brunswick, Georgia. WSFN programming is simulcast on WFNS 1350 AM and W279BC 103.7 FM. Southern Media Interactive LLC
also owns WSEG at Savannah and WFNS at Blackshear.
</item 4>

<item 5>
Wes Schulmerich
Edward Wesley Schulmerich (August 21, 1901 – June 26, 1985) was an American Major League Baseball player from the state of Oregon. A native of the state, he
played baseball and football at what is now Oregon State University where he participated in three sports. On the football team, he played three positions and
earned the nickname of Ironhorse and all-conference honors. In baseball, he was a right-handed outfielder and after leaving school started his professional
career in the minor leagues. Schulmerich then became the first player from the school to make it to the Major Leagues, playing for three teams in the early
1930s. He is a member of the Oregon State University Sports Hall of Fame and the Oregon Sports Hall of Fame.
</item 5>

<item 6>
Army–Navy Game
Army -- Navy Game Army Black Knights Navy Midshipmen Sport College football First meeting November 29, 1890 Latest meeting December 9, 2017 Next meeting
December 8, 2018 Statistics Meetings total 118 All - time record Navy leads 60 -- 51 -- 7 Longest win streak Navy, 14 (2002 -- 2015) Current win streak Army, 2
(2016 -- present)
</item 6>

<item 7>
University of Notre Dame
The television station, NDtv, grew from one show in 2002 to a full 24-hour channel with original programming by September 2006. WSND-FM serves the student body
and larger South Bend community at 88.9 FM, offering students a chance to become involved in bringing classical music, fine arts and educational programming,
and alternative rock to the airwaves. Another radio station, WVFI, began as a partner of WSND-FM. More recently, however, WVFI has been airing independently and
is streamed on the Internet.
</item 7>

<item 8>
2018 NCAA Division I Men's Basketball Tournament
For the fourth time, the Alamodome and city of San Antonio are hosting the Final Four. This is the first tournament since 1994 in which no games were played in
an NFL stadium, as the Alamodome is a college football stadium, although the Alamodome hosted some home games for the New Orleans Saints during their 2005
season. The 2018 tournament featured three new arenas in previous host cities. Philips Arena, the home of the Atlanta Hawks and replacement for the previously
used Omni Coliseum, hosted the South regional games, and the new Little Caesars Arena, home of the Detroit Pistons and Detroit Red Wings, hosted games. And for
the first time since 1994, the tournament returned to Wichita and the state of Kansas where Intrust Bank Arena hosted first round games.
</item 8>

<item 9>
WFBG
WFBG (1290 AM) is a news/talk radio station broadcasting in Altoona, Pennsylvania. WFBG originally broadcast on the frequency of 1310 kilohertz and was known as
"The Voice of the Alleghenies".
</item 9>

<item 10>
Frank Boyden
Frank Boyden attended Amherst College, and graduated with the class of 1902. Soon after graduation Boyden secured a position as headmaster of Deerfield Academy,
at that time a public school, largely financed by the town of Deerfield, with an enrollment of fourteen boys and girls. Boyden's style of leadership was
characterized by strong personal relations with the boys, largely built through competitive sports teams. His mentorship of students became the characteristic
elan of the school. Boyden kept his desk in the hallway of the Main Building so as to keep the pulse of the school. As headmaster, he became known for taking in
students who had been expelled from other schools. Boyden, who had seen his work at the school as a steppingstone to law school, remained the school's
headmaster for sixty-six years. Through the years Deerfield joined the ranks of elite private schools such as Exeter and Andover.
</item 10>

<item 11>
Penn State Nittany Lions football
Established in 1887, the Nittany Lions have achieved numerous on - field successes, the most notable of which include two consensus national championships (1982
and 1986), four Big Ten Conference Championships (in 1994, 2005, 2008, and 2016), and 48 appearances in college bowl games, with a postseason bowl record of 29
-- 17 -- 2. The team is also # 8 all - time in total - wins, one game behind Oklahoma and Alabama. The Nittany Lions play their home games at Beaver Stadium,
located on - campus in University Park, Pennsylvania. With an official seating capacity of 106,572, Beaver Stadium is the second - largest stadium in the
western hemisphere, behind only Michigan Stadium in Ann Arbor, Michigan. The team is currently coached by James Franklin.
</item 11>

<item 12>
WKHK
WKHK is a Country formatted broadcast radio station licensed to Colonial Heights, Virginia, serving Richmond and Petersburg in Virginia. WKHK is owned and
operated by SummitMedia. The station's studios and offices are located west of Richmond proper in unincorporated Chesterfield County, and its transmitter is
located in Bensley, Virginia.
</item 12>

<item 13>
WYFG
WYFG is a radio station simulcasting the Bible Broadcasting Network for the Gaffney, Spartanburg, and Greenville areas of South Carolina as well as some of the
western suburbs of the Charlotte area.
</item 13>

<item 14>
Arkansas Razorbacks football
The Arkansas Razorbacks football program represents the University of Arkansas, located in Fayetteville, Arkansas, in the sport of American football. The
Razorbacks compete in the Football Bowl Subdivision (FBS) of the National Collegiate Athletic Association (NCAA) and the Western Division of the Southeastern
Conference (SEC). The program has 1 claimed national championship awarded by the Football Writers Association of America (FWAA) and Helms Athletic Foundation
(HAF) in 1964, 1 unclaimed national championship awarded by the Foundation for the Analysis of Competitions and Tournaments (FACT) in 1977, 13 conference
championships, 45 All - Americans, and an all - time record of 701 -- 475 -- 40. The Razorbacks are the 23rd - ranked team in college football history by total
number of wins. Home games are played at locations on or near the two largest campuses of the University of Arkansas System: Donald W. Reynolds Razorback
Stadium in Fayetteville, and War Memorial Stadium in Little Rock.
</item 14>

<item 15>
Veterans Memorial Soccer Complex
Hoops Family Field at Veterans Memorial Soccer Complex is a 1,006-capacity soccer-specific stadium in Huntington, West Virginia where it is the home of Marshall
University's men and women soccer teams. It was built on the former site of the Veterans Memorial Fieldhouse, which was demolished in order to build the
stadium. An inaugural double-header took place on August 23, 2013. The men's team held a scrimmage against Marshall alumni from past years resulting in a 2–0
victory. The women's team faced the Campbell University Fighting Camels and won 3–0.
</item 15>

<item 16>
Missouri Western State University
Missouri Western State University was founded in 1915 as a two-year institution called St. Joseph Junior College and held courses in the original location of
Central High School at 13th and Patee. In 1933 when Central High School moved to its current location the junior college relocated to the Robidoux Polytechnic
High School building at 10th Street between Edmond and Charles. In 1917 it adopted the Griffon as its mascot.
</item 16>

<item 17>
Mary Hicks
Mary Hicks is a professor Emeritus at Florida State University, Tallahassee, Florida. Mary Ward Hicks taught at Florida State University for 30 years in the
Interdivisional Program of Marriage and the Family. Before coming to Florida State University in 1973, Hicks received the award of “Outstanding Educator of
America” in 1972. In 1974, in St. Louis, Hicks received the Ernest G. Osborne Teaching Award. Educated at the University of Idaho and the University of
California, Hicks received her PhD in Child Development from Pennsylvania State University.
</item 17>

<item 18>
Fort Hill High School
Fort Hill High School is a four-year public high school in Cumberland, Maryland, United States, serving 780 students in grades 9 through 12.
</item 18>

<item 19>
University of Kansas
The University of Kansas (KU) is a public research university and the largest in the U.S. state of Kansas. KU branch campuses are located in the towns of
Lawrence, Wichita, Overland Park, Salina, and Kansas City, Kansas, with the main campus located in Lawrence on Mount Oread, the highest location in Lawrence.
Founded March 21, 1865, the university was opened in 1866, under a charter granted by the Kansas State Legislature in 1864 following enabling legislation passed
in 1863 under the Kansas State Constitution, adopted two years after the 1861 admission of the former Kansas Territory as the 34th state into the Union
following a very famous bloody internal civil war known as "Bleeding Kansas" during the 1850s.
</item 19>

<item 20>
NCAA Division I Women's Basketball Tournament
NCAA Division I Women's Basketball Tournament Current season, competition or edition: 2018 NCAA Division I Women's Basketball Tournament Sport Women's
Basketball Founded 1982 No. of teams 64 Country NCAA Division I (USA) Most recent champion (s) South Carolina (1st) Most titles Connecticut (11) TV partner (s)
ESPN, ESPN2, ESPNU, WatchESPN Official website NCAA.com
</item 20>

<item 21>
WCNV
WCNV is a Public Radio formatted broadcast radio station licensed to Heathsville, Virginia, serving the Kilmarnock/Warsaw area. WCNV is owned and operated by
Commonwealth Public Broadcasting Corporation and is a repeater station of WCVE-FM.
</item 21>

<item 22>
2004 United States presidential election
The following week, John Edwards won the South Carolina primary and finished a strong second in Oklahoma to Clark. Lieberman dropped out of the campaign the
following day. Kerry dominated throughout February and his support quickly snowballed as he won caucuses and primaries, taking in a string of wins in Michigan,
Washington, Maine, Tennessee, Washington, D.C., Nevada, Wisconsin, Utah, Hawaii, and Idaho. Clark and Dean dropped out during this time, leaving Edwards as the
only real threat to Kerry. Kucinich and Sharpton continued to run despite poor results at the polls.
</item 22>

<item 23>
FA Cup
The final has never been contested by two teams from outside the top division and there have only been eight winners who weren't in the top flight: Notts County
(1894); Tottenham Hotspur (1901); Wolverhampton Wanderers (1908); Barnsley (1912); West Bromwich Albion (1931); Sunderland (1973), Southampton (1976) and West
Ham United (1980). With the exception of Tottenham, these clubs were all playing in the second tier (the old Second Division) - Tottenham were playing in the
Southern League and were only elected to the Football League in 1908, meaning they are the only non-league winners of the FA Cup. Other than Tottenham's
victory, only 24 finalists have come from outside English football's top tier, with a record of 7 wins and 17 runners-up: and none at all from the third tier or
lower, Southampton (1902) being the last finalist from outside the top two tiers.
</item 23>

<item 24>
WFGS
WFGS-FM (103.7 FM, "Froggy 103.7") is a radio station located in Murray, Kentucky licensed by the Federal Communications Commission (FCC) and owned by Forever
Communications. The station airs a country music format. Froggy 103.7 is one of the most listened to radio stations in Western Kentucky and Northwest Tennessee
for country music.
</item 24>

<item 25>
Blue Chip Conference
The Blue Chip Conference is a high school athletic conference in southwestern Indiana, United States. The conference's members are small A or AA high schools
located in Daviess, Dubois, Gibson, Knox, and Martin counties. The BCC was founded in 1968, with Barr-Reeve, Bloomfield, Loogootee, North Daviess, North Knox,
South Knox, and Springs Valley. Barr-Reeve had to wait until 1969 to be released from the Patoka Valley Conference to play in the league, and Loogootee also had
to wait until 1970 to leave the Southwestern Indiana Conference. The conference grew to 11 schools in the mid-1970s, but for the most part has stabilized at
nine schools since then with the only exception being the 6 year period between the addition of Wood Memorial in 2000 and loss of Forest Park in 2006 where the
count was at 10.
</item 25>

<item 26>
Longest NCAA Division I football winning streaks
In American college football the longest NCAA Division I winning streak is held by the University of Oklahoma Sooners, who won 47 consecutive games between 1953
and 1957. The longest FCS winning streak is held by the North Dakota State Bison who won 33 consecutive games between 2012 and 2014.
</item 26>

<item 27>
Clemson–South Carolina rivalry
College comparison Clemson University University of South Carolina Location Clemson Columbia Students 23,406 34,618 School colors Clemson Orange and Regalia
Garnet and Black Nickname Tigers Gamecocks Mascot The Tiger and The Tiger Cub Cocky National Championships 5 10
</item 27>

<item 28>
Ted Wright Stadium
Ted Wright Stadium is a 13,500-seat multi-purpose stadium in Savannah, Georgia. The facility is located on the campus of Savannah State University and is named
in honor of Theodore Wright who served as the Tiger's head football coach from 1947-1949.
</item 28>

<item 29>
Fort Hill (Clemson, South Carolina)
Fort Hill, also known as the John C. Calhoun Mansion and Library, is a National Historic Landmark on the Clemson University campus in Clemson, South Carolina.
The house is significant as the home from 1825-50 of John C. Calhoun, a leading national politician of the period, and is now a museum and library maintained in
his memory.
</item 29>

<item 30>
WNFL
WNFL (1440 AM) is an American all-sports radio station located in Green Bay, Wisconsin. The station is locally owned and operated by Midwest Communications,
which owns six other stations in Northeast Wisconsin. WNFL is an affiliate of Fox Sports Radio, carrying much of their line-up. It airs one minute news updates
from CBS at approximately 45 minutes past the hour. In addition to the station's sports-talk offerings, WNFL airs Milwaukee Bucks basketball play-by-play and
local high school football and basketball games. Milwaukee Brewers baseball games during the work week are also on WNFL, with night and weekend games on sister
station WTAQ.
</item 30>

<item 31>
Sheridan Snyder Tennis Center
The Sheridan Snyder Tennis Center at the University of Virginia opened in 1997 right next to Memorial Gymnasium. The 13-court facility showcases Virginia's
men's and women's tennis teams.
</item 31>

<item 32>
2016 NCAA Division I Baseball Tournament
With each team winning a game in the championship series to force a winner - take - all Game 3, the tournament reached the maximum of 17 games for the first
time since 2003 when the finals expanded to best - of - three format (as opposed to a single, winner - take - all championship game). Coastal Carolina won the
deciding game, 4 - 3, becoming the first team since 1956 to win the title in its first CWS appearance. Coastal Carolina won six elimination games in NCAA
post-season play -- one in a Regional, three in the CWS double - elimination bracket, and two in the Championship Series. The runner - up, Arizona, won six
elimination games -- three in a Regional and three in the CWS double - elimination bracket, but lost their 7th, the last game of the Championship Series.
</item 32>

<item 33>
Northwestern University
The football team plays at Ryan Field (formerly known as Dyche Stadium); the basketball, wrestling, and volleyball teams play at Welsh-Ryan Arena.
Northwestern's athletic teams are nicknamed the Wildcats. Before 1924, they were known as "The Purple" and unofficially as "The Fighting Methodists." The name
Wildcats was bestowed upon the university in 1924 by Wallace Abbey, a writer for the Chicago Daily Tribune who wrote that even in a loss to the University of
Chicago, "Football players had not come down from Evanston; wildcats would be a name better suited to [Coach Glenn] Thistletwaite's boys." The name was so
popular that university board members made "wildcats" the official nickname just months later. In 1972, the student body voted to change the official nickname
from "Wildcats" to "Purple Haze" but the new name never stuck.
</item 33>

<item 34>
Washington University in St. Louis
In 2013, Washington University received a record 30,117 applications for a freshman class of 1,500 with an acceptance rate of 13.7%. More than 90% of incoming
freshmen whose high schools ranked were ranked in the top 10% of their high school classes. In 2006, the university ranked fourth overall and second among
private universities in the number of enrolled National Merit Scholar freshmen, according to the National Merit Scholar Corporation's annual report. In 2008,
Washington University was ranked #1 for quality of life according to The Princeton Review, among other top rankings. In addition, the Olin Business School's
undergraduate program is among the top 4 in the country. The Olin Business School's undergraduate program is also among the country's most competitive,
admitting only 14% of applicants in 2007 and ranking #1 in SAT scores with an average composite of 1492 M+CR according to BusinessWeek.
</item 34>

<item 35>
Fullerton Union High School
Fullerton Union High School is a public high school located in the Orange County, California city of Fullerton, United States operated by the Fullerton Joint
Union High School District.
</item 35>

<item 36>
Reese Court
Reese Court is a 6,000-seat multi-purpose arena in Cheney, Washington, on the campus of Eastern Washington University. It is home to the EWU Eagles basketball
team and replaced Eastern Washington Fieldhouse in 1975. It was the host venue of the 2004 Big Sky Conference men's basketball tournament, and is located
southwest of the football stadium, Roos Field.
</item 36>

<item 37>
Washington University in St. Louis
Washington University's North Campus and West Campus principally house administrative functions that are not student focused. North Campus lies in St. Louis
City near the Delmar Loop. The University acquired the building and adjacent property in 2004, formerly home to the Angelica Uniform Factory. Several University
administrative departments are located at the North Campus location, including offices for Quadrangle Housing, Accounting and Treasury Services, Parking and
Transportation Services, Army ROTC, and Network Technology Services. The North Campus location also provides off-site storage space for the Performing Arts
Department. Renovations are still ongoing; recent additions to the North Campus space include a small eatery operated by Bon Appétit Management Company, the
University's on-campus food provider, completed during spring semester 2007, as well as the Family Learning Center, operated by Bright Horizons and opened in
September 2010.
</item 37>

<item 38>
Ann Arbor, Michigan
Ann Arbor is a major scene of college sports, most notably at the University of Michigan, a member of the Big Ten Conference. Several well-known college sports
facilities exist in the city, including Michigan Stadium, the largest American football stadium in the world. The stadium was completed in 1927 and cost more
than $950,000 to build. It has a 109,901 seating capacity after multiple renovations were made. The stadium is colloquially known as "The Big House". Crisler
Center and Yost Ice Arena play host to the school's basketball (both men's and women's) and ice hockey teams, respectively. Concordia University, a member of
the NAIA, also fields sports teams.
</item 38>

<item 39>
WWNQ
WWNQ is a radio station licensed to Forest Acres, South Carolina, serving the Columbia, South Carolina market. Owned by Midlands Media Group LLC, the station
broadcasts a country music format branded as 94.3 The Dude.
</item 39>

<item 40>
Raleigh, North Carolina
North Carolina State University is located in southwest Raleigh where the Wolfpack competes nationally in 24 intercollegiate varsity sports as a member of the
Atlantic Coast Conference. The university's football team plays in Carter-Finley Stadium, the third largest football stadium in North Carolina, while the men's
basketball team shares the PNC Arena with the Carolina Hurricanes hockey club. The Wolfpack women's basketball, volleyball, and gymnastics as well as men's
wrestling events are held on campus at Reynolds Coliseum. The men's baseball team plays at Doak Field.
</item 40>

<item 41>
WNEC-FM
WNEC-FM (91.7 FM) is a radio station licensed to serve Henniker, New Hampshire. The station is owned by New England College. It airs a college radio format.
</item 41>

<item 42>
1976 FA Cup Final
United had finished third in the First Division that season, and were strong favourites, while unfancied Southampton had finished sixth in the Second Division.
In one of the biggest shocks in the history of the final, Southampton won 1 -- 0 through an 83rd - minute goal from Bobby Stokes. It was the first time
Southampton won a major trophy.
</item 42>

<item 43>
2004 United States presidential election
In March's Super Tuesday, Kerry won decisive victories in the California, Connecticut, Georgia, Maryland, Massachusetts, New York, Ohio, and Rhode Island
primaries and the Minnesota caucuses. Dean, despite having withdrawn from the race two weeks earlier, won his home state of Vermont. Edwards finished only
slightly behind Kerry in Georgia, but, failing to win a single state other than South Carolina, chose to withdraw from the presidential race. Sharpton followed
suit a couple weeks later. Kuninch did not leave the race officially until July.
</item 43>

<item 44>
1963 NCAA University Division Basketball Tournament
Loyola University Chicago, coached by George Ireland, won the national title with a 60 -- 58 overtime victory in the final game, over the University of
Cincinnati, coached by Ed Jucker. Art Heyman, of Duke University, was named the tournament's Most Outstanding Player. This tournament marked the last time that
a city was host to two straight Final Fours.
</item 44>

<item 45>
Texas A&M University
Texas A&M University (Texas A&M, TAMU / ˈtæmuː /, or A&M) is a coeducational public research university in College Station, Texas, United States. It is a state
university and is a member of the Texas A&M University System. The Texas A&M system endowment is one of the 10 biggest in the nation. Texas A&M's student body
is the largest in Texas and one of the largest in the United States. Texas A&M's designation as a land, sea, and space grant institution -- the only university
in Texas to hold all three designations -- reflects a range of research with ongoing projects funded by organizations such as the National Aeronautics and Space
Administration (NASA), the National Institutes of Health, the National Science Foundation, and the Office of Naval Research. In 2001, Texas A&M was inducted as
a member of the Association of American Universities. The school's students, alumni -- over 450,000 strong -- and sports teams are known as Aggies. The Texas
A&M Aggies athletes compete in 18 varsity sports as a member of the Southeastern Conference.
</item 45>

<item 46>
UConn Huskies women's basketball
UConn owns the two longest winning streaks, any gender, in college basketball history. The longest streak, 111 straight wins, started with a win against
Creighton on November 23, 2014, and ended on March 31, 2017 when a buzzer - beater at the end of the overtime caused a loss in the 2017 NCAA Final Four by
Mississippi State. The second streak counts 90 consecutive wins, including two undefeated seasons (2008 -- 09 and 2009 -- 10), and was delimited by two losses
against Stanford, the first on April 6, 2008 in the National Semifinals of the NCAA Tournament, and the second -- three seasons later -- on December 19, 2010.
</item 46>

<item 47>
Charlotte 49ers
The Charlotte 49ers represent the NCAA Division I sports teams of the University of North Carolina at Charlotte. A founding member of Conference USA (C-USA),
Charlotte rejoined the conference in 2013 after spending eight years as a member of the Atlantic 10 Conference. Previously, Charlotte was a charter member of
the Sun Belt Conference and was a member of the Metro Conference.
</item 47>

<item 48>
WNDE
WNDE (1260 AM) is a Sports formatted broadcast radio station licensed to Indianapolis, Indiana, serving the Indianapolis metropolitan area. The station, which
began broadcasting in 1924, is owned and operated by iHeartMedia. The WNDE broadcast license is held by Capstar TX LLC.
</item 48>

<item 49>
Eagle Field (stadium)
Eagle Field is a soccer-specific stadium located in Rock Hill, South Carolina, United States, on the campus of Winthrop University.
</item 49>

<item 50>
Lincoln Financial Field
Lincoln Financial Field is the home stadium of the National Football League's champions Philadelphia Eagles and the Temple Owls football team of Temple
University. It has a seating capacity of 69,176. It is located in South Philadelphia on Pattison Avenue between 11th and South Darien streets, also alongside I
- 95 as part of the South Philadelphia Sports Complex. Many locals refer to the stadium simply as ``The Linc ''.
</item 50>
=== END ITEM id=313a2aa3dbd5e799 ===
