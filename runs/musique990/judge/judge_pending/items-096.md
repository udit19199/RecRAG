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

=== ITEM id=6510a8fd7da0555f ===
Gold sentences and facts:
Sentence 0: Myanmar (also known as Burma) is the northwestern-most country of mainland Southeast Asia, bordering China, India, Bangladesh, Thailand and Laos. It lies along the Indian and Eurasian Plates, to the southeast of the Himalayas. To its west is the Bay of Bengal and to its south is the Andaman Sea. It is strategically located near major Indian Ocean shipping lanes.
  Fact 0.0: Myanmar is also known as Burma.
  Fact 0.1: Myanmar is the northwestern-most country of mainland Southeast Asia.
  Fact 0.2: Myanmar borders China, India, Bangladesh, Thailand and Laos.
  Fact 0.3: Myanmar lies along the Indian and Eurasian Plates.
  Fact 0.4: Myanmar lies to the southeast of the Himalayas.
  Fact 0.5: Myanmar has the Bay of Bengal to its west.
  Fact 0.6: Myanmar has the Andaman Sea to its south.
  Fact 0.7: Myanmar is strategically located near major Indian Ocean shipping lanes.
Sentence 1: Of the 47 AFC member associations, a total of 44 teams entered the competition. The final tournament hosts Thailand decided to participate in qualification despite having automatically qualified for the final tournament.
  Fact 1.0: Of the 47 AFC member associations, a total of 44 teams entered the competition.
  Fact 1.1: The final tournament hosts Thailand decided to participate in qualification.
  Fact 1.2: The final tournament hosts Thailand had automatically qualified for the final tournament.
Sentence 2: The official English name was changed by the country's government from the ``Union of Burma ''to the`` Union of Myanmar'' in 1989, and still later to the ``Republic of the Union of Myanmar '', which since then has been the subject of controversies and mixed incidences of adoption.
  Fact 2.0: The official English name was changed by the country's government from the "Union of Burma" to the "Union of Myanmar" in 1989.
  Fact 2.1: The country's name was later changed to the "Republic of the Union of Myanmar".
  Fact 2.2: The name "Republic of the Union of Myanmar" has since been the subject of controversies and mixed incidences of adoption.
Sentence 3: That Dam (Lao ທາດດຳ, meaning Black Stupa) is a large stupa located in Vientiane, Laos. Many Laotians believe it is inhabited by a seven-headed nāga who tried to protect them from an invasion by the Siamese army in 1827.
  Fact 3.0: That Dam (Lao ທາດດຳ, meaning Black Stupa) is a large stupa located in Vientiane, Laos.
  Fact 3.1: Many Laotians believe That Dam is inhabited by a seven-headed nāga.
  Fact 3.2: The seven-headed nāga tried to protect Laotians from an invasion by the Siamese army in 1827.

Retrieved items:
<item 1>
Thailand
Thailand (/ ˈtaɪlænd / TY - land), officially the Kingdom of Thailand and formerly known as Siam (until 1939 and again from 1946 to 1948), is a country at the
centre of the Indochinese peninsula in Southeast Asia. It is bordered to the north by Myanmar and Laos, to the east by Laos and Cambodia, to the south by the
Gulf of Thailand and Malaysia, and to the west by the Andaman Sea and the southern extremity of Myanmar. Its maritime boundaries include Vietnam in the Gulf of
Thailand to the southeast, and Indonesia and India on the Andaman Sea to the southwest. The capital and largest city is Bangkok. With around 69 million people,
Thailand is the 20th-most - populous country in the world.
</item 1>

<item 2>
Myanmar
The dynasty regrouped and defeated the Portuguese in 1613 and Siam in 1614. It restored a smaller, more manageable kingdom, encompassing Lower Myanmar, Upper
Myanmar, Shan states, Lan Na and upper Tenasserim. The Restored Toungoo kings created a legal and political framework whose basic features would continue well
into the 19th century. The crown completely replaced the hereditary chieftainships with appointed governorships in the entire Irrawaddy valley, and greatly
reduced the hereditary rights of Shan chiefs. Its trade and secular administrative reforms built a prosperous economy for more than 80 years. From the 1720s
onward, the kingdom was beset with repeated Meithei raids into Upper Myanmar and a nagging rebellion in Lan Na. In 1740, the Mon of Lower Myanmar founded the
Restored Hanthawaddy Kingdom. Hanthawaddy forces sacked Ava in 1752, ending the 266-year-old Toungoo Dynasty.
</item 2>

<item 3>
British Empire
Burma, which had been administered as part of the British Raj, and Sri Lanka gained their independence the following year in 1948. India, Pakistan and Sri Lanka
became members of the Commonwealth, while Burma chose not to join.
</item 3>

<item 4>
First Anglo-Burmese War
Fifteen thousand European and Indian soldiers died, together with an unknown number of Burmese military and civilian casualties. The high cost of the campaign
to the British, 5–13 million pounds sterling (£413 million – £1.07 billion as of 2018), contributed to a severe economic crisis in British India which cost the
East India Company its remaining privileges.For the Burmese Empire, it was the beginning of the end of their independence. The Third Burmese Empire, for a brief
time the terror of British India, was crippled and no longer a threat to the eastern frontier of British India. The Burmese would be crushed for years to come
by repaying the heavy indemnity of one million pounds (then US$5 million), a large sum at that time. The British would wage two more wars against a
much-weakened Burma, and swallow up the entire country by 1885.
</item 4>

<item 5>
Myanmar
The impact of the post-election reforms has been observed in numerous areas, including ASEAN's approval of Myanmar's bid for the position of ASEAN chair in
2014; the visit by United States Secretary of State Hillary Clinton in December 2011 for the encouragement of further progress, which was the first visit by a
Secretary of State in more than fifty years, during which Clinton met with the Burmese president and former military commander Thein Sein, as well as opposition
leader Aung San Suu Kyi; and the participation of Aung San Suu Kyi's National League for Democracy (NLD) party in the 2012 by-elections, facilitated by the
government's abolition of the laws that previously barred the NLD. As of July 2013, about 100 political prisoners remain imprisoned, while conflict between the
Burmese Army and local insurgent groups continues.
</item 5>

<item 6>
2018 Asia Cup
Originally, the tournament was scheduled to be played in India. It was moved to the United Arab Emirates, following ongoing political tensions between India and
Pakistan.
</item 6>

<item 7>
Geography of Myanmar
Myanmar (also known as Burma) is the northwestern-most country of mainland Southeast Asia, bordering China, India, Bangladesh, Thailand and Laos. It lies along
the Indian and Eurasian Plates, to the southeast of the Himalayas. To its west is the Bay of Bengal and to its south is the Andaman Sea. It is strategically
located near major Indian Ocean shipping lanes.
</item 7>

<item 8>
Myanmar
The most common way for travellers to enter the country seems to be by air. According to the website Lonely Planet, getting into Myanmar is problematic: "No bus
or train service connects Myanmar with another country, nor can you travel by car or motorcycle across the border – you must walk across.", and states that, "It
is not possible for foreigners to go to/from Myanmar by sea or river." There are a small number of border crossings that allow the passage of private vehicles,
such as the border between Ruili (China) to Mu-se, the border between Htee Kee (Myanmar) and Ban Phu Nam Ron (Thailand) (the most direct border between Dawei
and Kanchanaburi), and the border between Myawaddy (Myanmar) and Mae Sot (Thailand). At least one tourist company has successfully run commercial overland
routes through these borders since 2013. "From Mae Sai (Thailand) you can cross to Tachileik, but can only go as far as Kengtung. Those in Thailand on a visa
run can cross to Kawthaung but cannot venture farther into Myanmar."
</item 8>

<item 9>
Myanmar
Under British administration, Myanmar was the second-wealthiest country in South-East Asia. It had been the world's largest exporter of rice. Myanmar also had a
wealth of natural and labour resources. British Burma began exporting crude oil in 1853, making it one of the earliest petroleum producers in the world. It
produced 75% of the world's teak and had a highly literate population. The wealth was however, mainly concentrated in the hands of Europeans. In 1930s,
agricultural production fell dramatically as international rice prices declined, and did not recover for several decades.
</item 9>

<item 10>
Myanmar
The Rohingya people have consistently faced human rights abuses by the Burmese regime that has refused to acknowledge them as Burmese citizens (despite some of
them having lived in Burma for over three generations)—the Rohingya have been denied Burmese citizenship since the enactment of a 1982 citizenship law. The law
created three categories of citizenship: citizenship, associate citizenship, and naturalised citizenship. Citizenship is given to those who belong to one of the
national races such as Kachin, Kayah (Karenni), Karen, Chin, Burman, Mon, Rakhine, Shan, Kaman, or Zerbadee. Associate citizenship is given to those who cannot
prove their ancestors settled in Myanmar before 1823, but can prove they have one grandparent, or pre-1823 ancestor, who was a citizen of another country, as
well as people who applied for citizenship in 1948 and qualified then by those laws. Naturalized citizenship is only given to those who have at least one parent
with one of these types of Burmese citizenship or can provide "conclusive evidence" that their parents entered and resided in Burma prior to independence in
1948.
</item 10>

<item 11>
That Dam
That Dam (Lao ທາດດຳ, meaning Black Stupa) is a large stupa located in Vientiane, Laos. Many Laotians believe it is inhabited by a seven-headed nāga who tried to
protect them from an invasion by the Siamese army in 1827.
</item 11>

<item 12>
Myanmar
For most of its independent years, the country has been engrossed in rampant ethnic strife and Burma's myriad ethnic groups have been involved in one of the
world's longest-running ongoing civil wars. During this time, the United Nations and several other organisations have reported consistent and systematic human
rights violations in the country. In 2011, the military junta was officially dissolved following a 2010 general election, and a nominally civilian government
was installed. While former military leaders still wield enormous power in the country, Burmese Military have taken steps toward relinquishing control of the
government. This, along with the release of Aung San Suu Kyi and political prisoners, has improved the country's human rights record and foreign relations, and
has led to the easing of trade and other economic sanctions. There is, however, continuing criticism of the government's treatment of the Muslim Rohingya
minority and its poor response to the religious clashes. In the landmark 2015 election, Aung San Suu Kyi's party won a majority in both houses, ending military
rule.
</item 12>

<item 13>
Myanmar
In English, the country is popularly known as either "Burma" or "Myanmar" i/ˈmjɑːnˌmɑːr/. Both these names are derived from the name of the majority Burmese
Bamar ethnic group. Myanmar is considered to be the literary form of the name of the group, while Burma is derived from "Bamar", the colloquial form of the
group's name. Depending on the register used, the pronunciation would be Bama (pronounced: [bəmà]) or Myamah (pronounced: [mjəmà]). The name Burma has been in
use in English since the 18th century.
</item 13>

<item 14>
Names of Myanmar
Ma Thanegi records that the first use of the name 'Mranma' for the country is to be found on a 3 feet (91 cm) high stone inscription dated 597 ME (Traditional
Burmese calendar) or 1235 CE. The stone is from the reign of Kyaswa, (1234 - 1250) son of King Htilominlo (Nadaungmya), Bagan. It is written in early Burmese
script. Although the middle of the front side of this stone is damaged, the first line of the better - protected reverse side clearly shows မြန်မာပြည် (``Mranma
kingdom ''). The inscription is known as the 'Yadana Kon Htan Inscription'. At present it is in Bagan recorded as stone number 43 in the Archaeological
Department's collection.
</item 14>

<item 15>
Myanmar
In 1988, unrest over economic mismanagement and political oppression by the government led to widespread pro-democracy demonstrations throughout the country
known as the 8888 Uprising. Security forces killed thousands of demonstrators, and General Saw Maung staged a coup d'état and formed the State Law and Order
Restoration Council (SLORC). In 1989, SLORC declared martial law after widespread protests. The military government finalised plans for People's Assembly
elections on 31 May 1989. SLORC changed the country's official English name from the "Socialist Republic of the Union of Burma" to the "Union of Myanmar" in
1989.
</item 15>

<item 16>
Names of Myanmar
The official English name was changed by the country's government from the ``Union of Burma ''to the`` Union of Myanmar'' in 1989, and still later to the
``Republic of the Union of Myanmar '', which since then has been the subject of controversies and mixed incidences of adoption.
</item 16>

<item 17>
British Raj
This system of governance was instituted on 28 June 1858, when, after the Indian Rebellion of 1857, the rule of the British East India Company was transferred
to the Crown in the person of Queen Victoria (who, in 1876, was proclaimed Empress of India). It lasted until 1947, when Britain ′ s Indian Empire was
partitioned into two sovereign dominion states: the Dominion of India (later the Republic of India) and the Dominion of Pakistan (later the Islamic Republic of
Pakistan, the eastern part of which, still later, became the People's Republic of Bangladesh). At the inception of the Raj in 1858, Lower Burma was already a
part of British India; Upper Burma was added in 1886, and the resulting union, Burma, was administered as an autonomous province until 1937, when it became a
separate British colony, gaining its own independence in 1948.
</item 17>

<item 18>
Myanmar
Myanmar (myan-MAR i/miɑːnˈmɑːr/ mee-ahn-MAR, /miˈɛnmɑːr/ mee-EN-mar or /maɪˈænmɑːr/ my-AN-mar (also with the stress on first syllable); Burmese pronunciation:
[mjəmà]),[nb 1] officially the Republic of the Union of Myanmar and also known as Burma, is a sovereign state in Southeast Asia bordered by Bangladesh, India,
China, Laos and Thailand. One-third of Myanmar's total perimeter of 1,930 km (1,200 miles) forms an uninterrupted coastline along the Bay of Bengal and the
Andaman Sea. The country's 2014 census revealed a much lower population than expected, with 51 million people recorded. Myanmar is 676,578 square kilometres
(261,227 sq mi) in size. Its capital city is Naypyidaw and its largest city is Yangon (Rangoon).
</item 18>

<item 19>
Myanmar
Myanmar has received extensive military aid from China in the past Myanmar has been a member of ASEAN since 1997. Though it gave up its turn to hold the ASEAN
chair and host the ASEAN Summit in 2006, it chaired the forum and hosted the summit in 2014. In November 2008, Myanmar's political situation with neighbouring
Bangladesh became tense as they began searching for natural gas in a disputed block of the Bay of Bengal. Controversy surrounding the Rohingya population also
remains an issue between Bangladesh and Myanmar.
</item 19>

<item 20>
First Anglo-Burmese War
The First Anglo-Burmese War, also known as the First Burma War, (Burmese: ပထမ အင်္ဂလိပ် မြန်မာ စစ်; [pətʰəma̰ ɪ́ɴɡəleiʔ mjəmà sɪʔ]; 5 March 1824 – 24 February
1826) was the first of three wars fought between the British and Burmese empires in the 19th century. The war, which began primarily over the control of
Northeastern India, ended in a decisive British victory, giving the British total control of Assam, Manipur, Cachar and Jaintia as well as Arakan Province and
Tenasserim. The Burmese were also forced to pay an indemnity of one million pounds sterling, and sign a commercial treaty.This war was the longest and most
expensive war in British Indian history.
</item 20>
=== END ITEM id=6510a8fd7da0555f ===

=== ITEM id=b8abe7e940580db0 ===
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
Lâm Đồng Province
Lâm Đồng () is a province located in the Central Highlands () region of Vietnam. Its capital is Da Lat. Lâm Đồng borders Khánh Hòa Province and Ninh Thuận
Province to the east, Đồng Nai Province to the southwest, Bình Thuận Province to the southeast, Đắk Lắk Province to the north, and Đắk Nông Province to the
northwest. It is the only Central Highlands province which does not share its western border with Cambodia.
</item 2>

<item 3>
Tham Non
Tham Non is a cave to the north of Vang Vieng, Laos. It is located in close proximity to the Nam Song River.
</item 3>

<item 4>
Lâm Thao District
Lâm Thao is a rural district of Phú Thọ Province in the Northeast region of Vietnam. As of 2003 the district had a population of 106,610. The district covers an
area of 115 km². The district capital lies at Lâm Thao.
</item 4>

<item 5>
Viengthong District, Houaphanh
Viengthong is a district ("muang") of Houaphanh Province in northeastern Laos. It is the gateway to the Nam Et-Phou Louey National Protected Area (NPA), which
is home to a number of endangered species including tigers. The park headquarters are in the town.
</item 5>

<item 6>
Sa Thầy District
Sa Thầy is a rural district of Kon Tum Province in the Central Highlands region of Vietnam. This is a very mountainous district, with many hydro electric dam
projects located along the major rivers. The district has one of the lowest population densities in Vietnam. As of 2003 the district had a population of 29,605.
The district covers an area of 2,412 km². The district capital lies at Sa Thầy.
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
Zone 5 Military Museum, Danang
The Zone 5 Military Museum (Bao Tang Khu 5) is a military museum located at 3 Duy Tân, Da Nang, Vietnam. It covers all Vietnamese resistance to foreign
occupation from the Chinese occupation, the First Indochina War with the French, the Vietnam War and the current standoff with China over the Spratly Islands
and the Paracel Islands.
</item 9>

<item 10>
Kon Tum Province
Kon Tum Province lies in the Central Highlands region of Vietnam and shares borders with Laos and Cambodia. It has an area of 9,934 square km and a population
of approximately 530,000. The economy is primarily agricultural.
</item 10>
=== END ITEM id=b8abe7e940580db0 ===

=== ITEM id=38e1b1736a4a7636 ===
Gold sentences and facts:
Sentence 0: "One Last Time" is a song recorded by American singer Ariana Grande for her second studio album "My Everything". It was written by David Guetta, Savan Kotecha, Giorgio Tuinfort, Rami Yacoub, and Carl Falk. The song was produced by the latter two, with Tuinfort serving as a co-producer and Ilya serving both as a co-producer and vocal producer. "One Last Time" was first released on the iTunes Store on August 22, 2014 as the second promotional single from the album. On February 10, 2015, the song was sent to contemporary hit radio as the fifth and final single from the album. A French version of the song featuring French singer Kendji Girac, alternatively titled "Attends-moi", was released on February 16, 2015 in France, Belgium and Switzerland. It is also included on the deluxe version of Girac's debut studio album "Kendji" (2015). An Italian version of the song featuring Italian rapper Fedez was released on May 26, 2015 only in Italy.
  Fact 0.0: "One Last Time" is a song recorded by American singer Ariana Grande for her second studio album "My Everything".
  Fact 0.1: "One Last Time" was written by David Guetta, Savan Kotecha, Giorgio Tuinfort, Rami Yacoub, and Carl Falk.
  Fact 0.2: "One Last Time" was produced by Rami Yacoub and Carl Falk.
  Fact 0.3: Giorgio Tuinfort served as a co-producer of "One Last Time".
  Fact 0.4: Ilya served as a co-producer of "One Last Time".
  Fact 0.5: Ilya served as vocal producer of "One Last Time".
  Fact 0.6: "One Last Time" was first released on the iTunes Store on August 22, 2014.
  Fact 0.7: "One Last Time" was released as the second promotional single from the album.
  Fact 0.8: On February 10, 2015, "One Last Time" was sent to contemporary hit radio.
  Fact 0.9: "One Last Time" was the fifth and final single from the album.
  Fact 0.10: A French version of "One Last Time" featuring French singer Kendji Girac, titled "Attends-moi", was released on February 16, 2015 in France, Belgium and Switzerland.
  Fact 0.11: The French version is included on the deluxe version of Girac's debut studio album "Kendji" (2015).
  Fact 0.12: An Italian version of "One Last Time" featuring Italian rapper Fedez was released on May 26, 2015.
  Fact 0.13: The Italian version was released only in Italy.
Sentence 1: The music video was filmed in early January 2015 and it also stars Matt Bennett, who was also Grande's co-star from the Nickelodeon sitcom Victorious. Max Landis also confirmed that one of the voices of the news reporters in the beginning of the video was actress Elizabeth Gillies, who also co-starred in Victorious with Grande and Bennett. Gillies previously appeared Grande's music video for her single ``Right There ''(2013). Around that time, Max Landis revealed`` One Last Time'' as Grande's next single after tweeting, ``Earth will pass catastrophically through the tail of the comet Eurydice in one week. Gather family and lovers close, one... last... time ''. The lyric video for`` One Last Time'' was released on Grande's official Vevo on February 6, 2015, at the same time it was announced that the music video was finished. On February 12, 2015, three days before the release of the music video, Grande released a teaser of the music video via Instagram. The music video was visually presented as a found footage, similar to Landis' previous work Chronicle. The ``One Last Time ''music video was released on February 15, 2015 on Vevo. It surpassed 100 million views on June 8, making it Grande's sixth Vevo - certified music video after`` Love Me Harder''.
  Fact 1.0: The music video for "One Last Time" was filmed in early January 2015.
  Fact 1.1: The music video stars Matt Bennett.
  Fact 1.2: Matt Bennett was Grande's co-star from the Nickelodeon sitcom Victorious.
  Fact 1.3: Max Landis confirmed that one of the voices of the news reporters at the beginning of the video was actress Elizabeth Gillies.
  Fact 1.4: Elizabeth Gillies co-starred in Victorious with Grande and Bennett.
  Fact 1.5: Elizabeth Gillies previously appeared in Grande's music video for her single "Right There" (2013).
  Fact 1.6: Around that time, Max Landis revealed "One Last Time" as Grande's next single after tweeting about the comet Eurydice.
  Fact 1.7: The lyric video for "One Last Time" was released on Grande's official Vevo on February 6, 2015.
  Fact 1.8: The lyric video was released at the same time it was announced that the music video was finished.
  Fact 1.9: On February 12, 2015, three days before the release of the music video, Grande released a teaser of the music video via Instagram.
  Fact 1.10: The music video was visually presented as found footage.
  Fact 1.11: The music video is similar to Landis' previous work Chronicle.
  Fact 1.12: The music video was released on February 15, 2015 on Vevo.
  Fact 1.13: The music video surpassed 100 million views on June 8.
  Fact 1.14: The music video made "One Last Time" Grande's sixth Vevo-certified music video.
  Fact 1.15: "Love Me Harder" was Grande's Vevo-certified music video before "One Last Time".

Retrieved items:
<item 1>
I Won't Let You Down (OK Go song)
``I Wo n't Let You Down ''is a single by American rock band OK Go that was released as a single in December 8, 2014 and is part of their album Hungry Ghosts.
The video for the song was released on October 27, 2014. Like many of the band's past videos, the video is a one shot take recorded in double time showing the
band members and several hundred dancers on personal transportation devices performing intricate choreographed routines while filmed by a camera on a multirotor
aerial drone.
</item 1>

<item 2>
Just One Last Time
"Just One Last Time" is a song performed by French DJ and music producer David Guetta, featuring vocals from Swedish vocal duo Taped Rai. The track was released
as the second single from the re-release of "Nothing but the Beat", 2.0, and serves as the album's eighth single overall. The song was released via digital
download on November 15, 2012, and was released as a CD single on February 8, 2013. The song is used as the theme song for the film "A Good Day to Die Hard"
(2013).
</item 2>

<item 3>
...Baby One More Time (song)
In 2011,``... Baby One More Time'' was voted the best music video of the 1990s. It has been featured on all of her greatest hits and other compilation albums.
</item 3>

<item 4>
Cry Me a River (Justin Timberlake song)
The video begins with a blonde woman, played by model and actress Lauren Hastings (allegedly portraying Britney Spears), walking out of her house hand - in -
hand with an unidentified man. The couple leaves in the woman's car (a silver Porsche) as Timberlake rolls down the window of a black Mercedes, from which he
and his friend have been watching the woman. Timberlake breaks into the house by throwing a rock through a window and proceeds through the woman's house, with
anti-gravity jumps and slides, not causing any other visible damage, except for kicking a picture frame of the woman across the living room. Then he searches
some drawers and finds a video camera, while the driver of the car, Timbaland, signals for his female accomplice in the back of the car, played by model Kiana
Bessa, to go in. She enters the house and goes with Timberlake to a bedroom, where she starts to undress and kiss him while being filmed. They stay in the
bedroom for a moment; then the accomplice exits the house but Timberlake stays.
</item 4>

<item 5>
The One (video)
Michael Jackson The One is the DVD release of a CBS special that aired in January 2004. Released by Epic Records, it includes interviews with other celebrities
about Jackson's influence on music and pop culture, and also contains clips from Jackson's previous music videos. It was certified Gold in the US five months
after release, with shipments amassing 50,000 units by that point. The certification body of the US—the RIAA—recognizes the DVD as an official Michael Jackson
production. It was also released on Video CD format, in several Asian countries such as India and Thailand.
</item 5>

<item 6>
The One That Got Away (Katy Perry song)
Rob Sheffield from Rolling Stone stated that when Perry sings,' I was June, and you were my Johnny Cash, '`` it's understood that she's thinking of the scrubbed
- up Hollywood version of June and Johnny, from Walk the Line.'' In 2017, the singer revealed that ``The One That Got Away ''was about Josh Groban.
</item 6>

<item 7>
One Last Time (Ariana Grande song)
The music video was visually presented as a found footage, similar to Landis' previous work Chronicle. The ``One Last Time ''music video was released on
February 15, 2015 on Vevo. It surpassed 100 million views on June 8, making it Grande's sixth Vevo - certified music video after`` Love Me Harder''.
</item 7>

<item 8>
One Last Time (Ariana Grande song)
"One Last Time" is a song recorded by American singer Ariana Grande for her second studio album "My Everything". It was written by David Guetta, Savan Kotecha,
Giorgio Tuinfort, Rami Yacoub, and Carl Falk. The song was produced by the latter two, with Tuinfort serving as a co-producer and Ilya serving both as a
co-producer and vocal producer. "One Last Time" was first released on the iTunes Store on August 22, 2014 as the second promotional single from the album. On
February 10, 2015, the song was sent to contemporary hit radio as the fifth and final single from the album. A French version of the song featuring French
singer Kendji Girac, alternatively titled "Attends-moi", was released on February 16, 2015 in France, Belgium and Switzerland. It is also included on the deluxe
version of Girac's debut studio album "Kendji" (2015). An Italian version of the song featuring Italian rapper Fedez was released on May 26, 2015 only in Italy.
</item 8>

<item 9>
You're Still the One
It depicts Twain on a beach at night and features model John Devoe, who later appeared in her video for ``That Do n't Impress Me Much ''. The video received
heavy rotation, it was Twain's first video to be played on non-country - specific stations such as MTV, VH1, and MuchMusic. The video won awards at the
Billboard Music Video Awards, VH1 Viewer's Choice Awards, and was nominated for an MTV Video Music Award. Two versions of the video were made, one with the
'Original Album Version', released to country channels, and the 'International Version' released to pop and international stations. The 'International Version'
of the video is available on Twain's DVD The Platinum Collection.
</item 9>

<item 10>
One Last Time (Ariana Grande song)
The music video was filmed in early January 2015 and it also stars Matt Bennett, who was also Grande's co-star from the Nickelodeon sitcom Victorious. Max
Landis also confirmed that one of the voices of the news reporters in the beginning of the video was actress Elizabeth Gillies, who also co-starred in
Victorious with Grande and Bennett. Gillies previously appeared Grande's music video for her single ``Right There ''(2013). Around that time, Max Landis
revealed`` One Last Time'' as Grande's next single after tweeting, ``Earth will pass catastrophically through the tail of the comet Eurydice in one week. Gather
family and lovers close, one... last... time ''. The lyric video for`` One Last Time'' was released on Grande's official Vevo on February 6, 2015, at the same
time it was announced that the music video was finished. On February 12, 2015, three days before the release of the music video, Grande released a teaser of the
music video via Instagram.
</item 10>
=== END ITEM id=38e1b1736a4a7636 ===

=== ITEM id=24eeedaf81f3f99d ===
Gold sentences and facts:
Sentence 0: The Bourne Deception is the title for the novel by Eric Van Lustbader and the seventh novel in the Jason Bourne series created by Robert Ludlum. It was released on June 9, 2009. It is Lustbader's fourth Bourne novel, following "The Bourne Sanction," which was published in 2008.
  Fact 0.0: The Bourne Deception is the title of the novel by Eric Van Lustbader.
  Fact 0.1: The Bourne Deception is the seventh novel in the Jason Bourne series created by Robert Ludlum.
  Fact 0.2: The Bourne Deception was released on June 9, 2009.
  Fact 0.3: The Bourne Deception is Lustbader's fourth Bourne novel.
  Fact 0.4: The Bourne Deception follows 'The Bourne Sanction', which was published in 2008.
Sentence 1: The titular character Jason Bourne does not appear in The Bourne Legacy, because actor Matt Damon chose not to return for the fourth film, due to Paul Greengrass not directing. Bourne is shown in pictures and mentioned by name several times throughout the film. Tony Gilroy, co-screenwriter of the first three films, sought to continue the story of the film series without changing its key events, and parts of The Bourne Legacy take place at the same time as the previous film, The Bourne Ultimatum (2007).
  Fact 1.0: The titular character Jason Bourne does not appear in The Bourne Legacy.
  Fact 1.1: Matt Damon chose not to return for the fourth film because Paul Greengrass was not directing.
  Fact 1.2: Jason Bourne is shown in pictures in The Bourne Legacy.
  Fact 1.3: Jason Bourne is mentioned by name several times throughout The Bourne Legacy.
  Fact 1.4: Tony Gilroy, co-screenwriter of the first three films, sought to continue the story of the film series without changing its key events.
  Fact 1.5: Parts of The Bourne Legacy take place at the same time as the previous film, The Bourne Ultimatum (2007).

Retrieved items:
<item 1>
Deepwater Horizon (film)
On August 19, 2014, casting began, with actor Mark Wahlberg added in the lead role of the film. Wahlberg plays Mike Williams, a real - life electronics
technician on the Deepwater Horizon oil rig. On March 18, 2015, Gina Rodriguez was set to play a woman named Andrea Fleytas, who was on the bridge on board the
Deepwater Horizon at the time of the blowout, and frantically tried to contact the Coast Guard. On April 10, 2015, Deadline reported that Dylan O'Brien was in
talks to play Caleb Holloway. Kurt Russell joined the film on the same day O'Brien was in talks. Soon after, John Malkovich was confirmed cast, as a BP
representative who fatally underestimates the dangers of working on the rig. Kate Hudson was announced as a cast member in May, 2015, and playing the wife of
Wahlberg's character; her role will be her first on - screen pairing with Russell, her stepfather, although they shared no dialogue in the film.
</item 1>

<item 2>
The Bourne Betrayal
The Bourne Betrayal is the title for the novel by Eric Van Lustbader and the fifth novel in the Jason Bourne series created by Robert Ludlum. It was published
in June 2007. It is Lustbader's second Bourne novel, following "The Bourne Legacy" that was published in 2004. Lustbader has written a sequel to "The Bourne
Betrayal" titled "The Bourne Sanction".
</item 2>

<item 3>
Shooter (TV series)
Shooter Promo art Genre Drama Action Thriller Based on Point of Impact by Stephen Hunter Developed by John Hlavin Starring Ryan Phillippe Shantel VanSanten
Cynthia Addai - Robinson Eddie McClintock Omar Epps Josh Stewart Gerald McRaney Composer (s) Bobby Krlic Country of origin United States Original language (s)
English No. of seasons No. of episodes 31 (list of episodes) Production Executive producer (s) Lorenzo di Bonaventura John Hlavin Stephen Levinson Mark Wahlberg
Producer (s) Ryan Phillippe Production location (s) Vancouver, British Columbia Santa Clarita, California Cinematography Michael Eley Jamie Reynoso Editor (s)
Gary D. Roach William Yeh Amy McGrath Zack Arnold Production company (s) Leverage Entertainment Closest to the Hole Productions Universal Cable Productions
Paramount Television Distributor NBCUniversal Television Distribution CBS Television Distribution Release Original network USA Network Original release November
15, 2016 (2016 - 11 - 15) -- September 13, 2018 (2018 - 09 - 13) External links Website
</item 3>

<item 4>
Bourne (film series)
Film U.S. release date Director Screenwriter (s) Story by Producer (s) The Bourne Identity June 14, 2002 (2002 - 06 - 14) Doug Liman Tony Gilroy and William
Blake Herron Doug Liman, Patrick Crowley and Richard N. Gladstein The Bourne Supremacy July 23, 2004 (2004 - 07 - 23) Paul Greengrass Tony Gilroy Frank
Marshall, Patrick Crowley and Paul L. Sandberg The Bourne Ultimatum August 3, 2007 (2007 - 08 - 03) Tony Gilroy, Scott Z. Burns and George Nolfi Tony Gilroy The
Bourne Legacy August 10, 2012 (2012 - 08 - 10) Tony Gilroy Tony Gilroy and Dan Gilroy Frank Marshall, Patrick Crowley, Jeffrey M. Weiner and Ben Smith Jason
Bourne July 29, 2016 (2016 - 07 - 29) Paul Greengrass Paul Greengrass and Christopher Rouse Matt Damon, Paul Greengrass, Gregory Goodman, Frank Marshall,
Jeffrey M. Weiner and Ben Smith
</item 4>

<item 5>
Patrick Bergin
Patrick Connolly Bergin (born 4 February 1951) is an Irish actor perhaps best known for his leading role opposite Julia Roberts in Sleeping with the Enemy
(1991) and for playing the villainous Aidan Maguire in the BBC soap EastEnders (2017 -- present).
</item 5>

<item 6>
The Book of Eli
Denzel Washington as Eli Gary Oldman as Carnegie Mila Kunis as Solara Ray Stevenson as Redridge Jennifer Beals as Claudia Evan Jones as Martz Joe Pingue as Hoyt
Frances de la Tour as Martha Michael Gambon as George Tom Waits as Engineer Chris Browning as Hijack Leader Malcolm McDowell as Lombardi (uncredited)
</item 6>

<item 7>
Jaime Murray
Jaime Murray (born 21 July 1976) is an English actress, known for playing Stacie Monroe in the BBC series Hustle (2004 -- 2012), Lila West in the Showtime
series Dexter (2007), Gaia in the Starz miniseries Spartacus: Gods of the Arena (2011), Olivia Charles in The CW series Ringer (2011 -- 2012), Helena G. Wells
in the Syfy series Warehouse 13 (2010 -- 2014), Stahma Tarr in the Syfy series Defiance (2013 -- 2015), Fiona / the Black Fairy in the ABC series Once Upon a
Time (2016 -- 2017) and Antoinette in the CW series The Originals (2018).
</item 7>

<item 8>
Separate Lies
Separate Lies is a 2005 British drama film directed by Julian Fellowes, who also wrote the screenplay, updating the 1951 novel "A Way Through the Wood" by Nigel
Balchin, which had already been turned into a stage play under the title "Waiting for Gillian" in 1957. The film stars Tom Wilkinson, Emily Watson and Rupert
Everett. "Separate Lies" marked the directorial debut of Julian Fellowes, who had worked mostly as an actor and won an Academy Award with his screenplay for
Robert Altman's "Gosford Park".
</item 8>

<item 9>
Every Secret Thing (film)
Every Secret Thing is a 2014 American crime film directed by Amy J. Berg and written by Nicole Holofcener, based on a 2004 novel of the same name written by
Laura Lippman. The film stars Diane Lane, Elizabeth Banks, Dakota Fanning, Danielle Macdonald, and Nate Parker, and is notable for being Academy Award-winning
actress Frances McDormand's debut as producer. The film was released theatrically on May 15, 2015 and on home video on August 4, 2015.
</item 9>

<item 10>
Once Upon a Time in Venice
Bruce Willis as Steve Ford, a Los Angeles private detective whose dog is stolen by a gang. Jason Momoa as Spyder, a drug lord who forces Steve to do some jobs
for the safety of his dog. John Goodman as Dave Phillips, Steve's best friend. Thomas Middleditch as John, an assistant in his operation to Steve. Famke Janssen
as Katey Ford, Steve's sister - in - law. Adam Goldberg as Lou the Jew, a real estate developer Elisabeth Röhm as Anne Phillips, Dave's ex Stephanie Sigman as
Lupe, Spyder's girlfriend. Wood Harris as Prince Christopher McDonald as Mr. Carter Adrian Martinez as Tino, the owner of a local pizza store who wants to help
Steve. Kal Penn as Rajeesh, a grocery store clerk. Ken Davitian as Yuri Victor Ortiz as Chewy Emily Robinson as Taylor Ralph Garman as Bum Ron Funches as Mocha
Jessica Gomes as Nola
</item 10>

<item 11>
The Beach (film)
The Beach is a 2000 English - language drama film directed by Danny Boyle and based on the 1996 novel of the same name by Alex Garland, which was adapted for
the film by John Hodge. The film stars Leonardo DiCaprio, Tilda Swinton, Virginie Ledoyen, Guillaume Canet, and Robert Carlyle. It was filmed on the Thai island
Koh Phi Phi.
</item 11>

<item 12>
John "Hannibal" Smith
Colonel John ``Hannibal ''Smith, played by George Peppard, is a fictional character and one of the four protagonists of the 1980s action - adventure television
series The A-Team. The producers originally had James Coburn in mind to play the part of Hannibal, but it eventually ended up going to Peppard.
</item 12>

<item 13>
Jaime Murray
Jaime Murray (born 21 July 1976) is an English actress, known for playing Stacie Monroe in the BBC series Hustle and Lila West in the Showtime series Dexter.
She is also known for her recurring roles as Gaia in the Starz miniseries Spartacus: Gods of the Arena, as Olivia Charles in The CW series Ringer, as Helena G.
Wells in the Syfy series Warehouse 13, as Stahma Tarr in the Syfy series Defiance, and as the Black Fairy in Once Upon a Time.
</item 13>

<item 14>
Adewale Akinnuoye-Agbaje
Adewale Akinnuoye - Agbaje (/ ˌædeɪˈwɑːleɪ ˌækɪˈnuː. eɪ ɑː ɡˈbɑːdʒeɪ /; born 22 August 1967) is an English actor and former fashion model. He is best known for
his roles as Lock - Nah in The Mummy Returns, Nykwana Wombosi in The Bourne Identity, Mr. Eko on Lost, and Simon Adebisi on Oz. His more recent roles include
Malko in the fifth season of the HBO series Game of Thrones, providing the voice to the title character on the animated series Major Lazer, Dave Duerson in the
NFL biopic drama Concussion, and Killer Croc in Suicide Squad.
</item 14>

<item 15>
Jenna Boyd
Jenna Boyd was born in Bedford, Texas and moved with her parents and younger brother Cayden (also an actor) to Los Angeles to pursue her acting career. After a
few small roles on television and film, Boyd's big break came when she was cast in The Missing, alongside Cate Blanchett and Evan Rachel Wood. Boyd's
performance was praised in critical reviews of this film, although the film itself was not particularly well received. Previously she had been in Dickie
Roberts: Former Child Star playing the daughter of a family hired by the title character (David Spade) to help him recapture his childhood. In 2005 Boyd played
the Leukemia - suffering Bailey Graffman in The Sisterhood of the Traveling Pants. Her recent roles include the Lifetime miniseries The Gathering in which she
played the daughter of a doctor (Peter Gallagher) searching for his wife and in the Ghost Whisperer episode ``Children of Ghosts ''she played a troubled
teenager living in a foster home. In 2017, she played Paige Hardaway, the`` practice girlfriend'' of the autistic main character, Sam Gardener, in the Netflix
Original Series Atypical.
</item 15>

<item 16>
Jenna Boyd
Jenna Boyd was born in Bedford, Texas and moved with her parents and younger brother Cayden (also an actor) to Los Angeles to pursue her acting career. After a
few small roles on television and film, Boyd's big break came when she was cast in The Missing, alongside Cate Blanchett and Evan Rachel Wood. Boyd's
performance was praised in critical reviews of this film, although the film itself was not particularly well received. Previously she had been in Dickie
Roberts: Former Child Star playing the daughter of a family hired by the title character (David Spade) to help him recapture his childhood. In 2005 Boyd played
the Leukemia - suffering Bailey Graffman in The Sisterhood of the Traveling Pants. Her recent roles include the Lifetime miniseries The Gathering in which she
played the daughter of a doctor (Peter Gallagher) searching for his wife and in the Ghost Whisperer episode ``Children of Ghosts ''she played a troubled
teenager living in a foster home. In 2017, she played Paige Hardaway, the`` practice girlfriend'' of the autistic main character, Sam Gardner, in the Netflix
Original Series Atypical.
</item 16>

<item 17>
Paul Bettany
Paul Bettany (born 27 May 1971) is an English actor. He is known for his voice role as J.A.R.V.I.S. and the Vision in the Marvel Cinematic Universe,
specifically the films Iron Man (2008), Iron Man 2 (2010), The Avengers (2012), Iron Man 3 (2013), Avengers: Age of Ultron (2015) and Captain America: Civil War
(2016), for which he garnered praise. He first came to the attention of mainstream audiences when he appeared in the British film Gangster No. 1 (2000), and
director Brian Helgeland's film A Knight's Tale (2001). He has gone on to appear in a wide variety of films, including A Beautiful Mind (2001), Master and
Commander: The Far Side of the World (2003), Dogville (2003), Wimbledon (2004), and the adaptation of the novel The Da Vinci Code (2006).
</item 17>

<item 18>
The Bourne Deception
The Bourne Deception is the title for the novel by Eric Van Lustbader and the seventh novel in the Jason Bourne series created by Robert Ludlum. It was released
on June 9, 2009. It is Lustbader's fourth Bourne novel, following "The Bourne Sanction," which was published in 2008.
</item 18>

<item 19>
Miles Straume
Miles Straume is a fictional character played by Ken Leung on the ABC television series "Lost". Miles is introduced early in the fourth season as a hotheaded
and sarcastic medium as a crew member aboard the freighter called the "Kahana" that is offshore the island where most of "Lost" takes place. Miles arrives on
the island and is eventually taken captive by John Locke (played by Terry O'Quinn), who suspects that those on the freighter are there to harm his fellow crash
survivors of Oceanic Airlines Flight 815 and expose the island to the general public. Miles is on a mission to obtain Ben Linus (Michael Emerson); instead, he
tries to cut a deal with Ben to lie to Miles's employer Charles Widmore (Alan Dale) that Ben is dead.
</item 19>

<item 20>
Paul Bettany
Paul Bettany (born 27 May 1971) is an English actor. He is known for his voice role as J.A.R.V.I.S. and the Vision in the Marvel Cinematic Universe,
specifically the films Iron Man (2008), Iron Man 2 (2010), The Avengers (2012), Iron Man 3 (2013), Avengers: Age of Ultron (2015), and Captain America: Civil
War (2016). He first came to the attention of mainstream audiences when he appeared in the British film Gangster No. 1 (2000), and director Brian Helgeland's
film A Knight's Tale (2001). He has gone on to appear in a wide variety of films, including A Beautiful Mind (2001), Master and Commander: The Far Side of the
World (2003), Dogville (2003), Wimbledon (2004), and the adaptation of the novel The Da Vinci Code (2006).
</item 20>

<item 21>
Marnie (film)
Margaret ``Marnie ''Edgar (Tippi Hedren) steals $10,000 from her employer's company safe and flees. She had used her charms on Sidney Strutt (Martin Gabel), a
tax consultant, to get a clerical job without references. After changing her appearance and identity, she makes a quick trip to a horse stable in Virginia,
where she keeps a horse named Forio, and then to Baltimore for a surprise visit to her mother, Bernice (Louise Latham). Though Bernice seems to care more for a
young neighbor named Jessie than she does for her own daughter, Marnie gives her money.
</item 21>

<item 22>
Keeping Up with the Joneses (film)
Jeff Gaffney (Zach Galifianakis) works as a Human Resources professional at a Defense contractor company called MBI, based in Atlanta. He and his wife Karen
(Isla Fisher) live in a nice cul - de-sac with their two children, who are away at summer camp. They make the acquaintance of their two new neighbors, Tim (Jon
Hamm) and Natalie Jones (Gal Gadot). Tim is a travel writer whose hobbies include glassblowing, and Natalie is a social media consultant, cooking blogger and
philanthropist. They are both impossibly good - looking, accomplished and stylish, yet overly friendly with the Gaffneys.
</item 22>

<item 23>
The Bourne Ultimatum
The Bourne Ultimatum is the third Jason Bourne novel written by Robert Ludlum and a sequel to "The Bourne Supremacy" (1986). First published in 1990, it was the
last Bourne novel to be written by Ludlum himself. Eric Van Lustbader wrote a sequel titled "The Bourne Legacy" fourteen years later.
</item 23>

<item 24>
24: Legacy
Consisting of 12 episodes, the show follows the life of war hero Eric Carter (Corey Hawkins) using real time method of narration. Miranda Otto plays Rebecca
Ingram, the former head of the now revived Counter Terrorist Unit in Washington, D.C. Set three years after the events of 24: Live Another Day, it adheres to
the real time concept of covering the events of a 24 - hour period and begins and ends at 12: 00 p.m. However, like Live Another Day, there is a 12 - hour time
jump within the final episode.
</item 24>

<item 25>
The Bourne Sanction
The Bourne Sanction is the title for the novel by Eric Van Lustbader and the sixth novel in the Jason Bourne series created by Robert Ludlum. It was released on
July 29, 2008. It is Lustbader's third Bourne novel, following "The Bourne Betrayal" that was published in 2007.
</item 25>

<item 26>
On Broadway (film)
On Broadway is an independent film, shot in Boston in May 2006, starring Joey McIntyre, Jill Flint, Eliza Dushku, Mike O'Malley, Robert Wahlberg, Amy Poehler
and Will Arnett.
</item 26>

<item 27>
James Remar
William James Remar (born December 31, 1953), is an American actor and voice actor. He played Richard, the on - off tycoon boyfriend of Kim Cattrall's character
in Sex and the City, Ajax in The Warriors (1979), homicidal maniac Albert Ganz in the thriller 48 Hrs. (1982), gangster Dutch Schultz in The Cotton Club (1984),
Lord Raiden in Mortal Kombat: Annihilation (1997), Giuseppe Salvatore in The CW TV series The Vampire Diaries, Jack Duff in Miracle on 34th Street (1994), and
Harry Morgan in the Showtime TV series Dexter. Since 2009, he has done voiceover work in ads for Lexus luxury cars. James Remar also studied acting at The
Neighborhood Playhouse School of the Theatre in New York City.
</item 27>

<item 28>
Baby Driver
Fleeing Atlanta, Baby and Debora run into a police roadblock. Debora prepares to ram it, but Baby stops her and surrenders, telling her she does not belong in
the world of crime. At Baby's trial, Joseph, Debora, and several people Baby saved during the robberies testify in his defense. Baby is sentenced to 25 years in
prison with a parole hearing after five years. He receives postcards from Debora, who promises to wait for him. Baby is released and finds Debora waiting, and
they kiss.
</item 28>

<item 29>
The Spy Who Dumped Me
The Spy Who Dumped Me is a 2018 American action comedy film directed by Susanna Fogel and co-written by Fogel and David Iserson. The film stars Mila Kunis, Kate
McKinnon, Justin Theroux, Sam Heughan, Hasan Minhaj and Gillian Anderson and follows two best friends who are chased through Europe by assassins after one of
their ex-boyfriends turns out to be a CIA agent. The film was released in the United States on August 3, 2018, by Lionsgate. It has grossed over $72 million and
received mixed reviews from critics, who questioned the film's intended genre and tone but praised the performances.
</item 29>

<item 30>
The Bourne Legacy (film)
The Bourne Legacy is a 2012 American action thriller film directed by Tony Gilroy, and is the fourth installment in the series of films adapted from the "Jason
Bourne" novels originated by Robert Ludlum and continued by Eric Van Lustbader, being preceded by "The Bourne Identity" (2002), "The Bourne Supremacy" (2004),
and "The Bourne Ultimatum" (2007). Although this film has the same title as Van Lustbader's first "Bourne" novel, "The Bourne Legacy", the actual screenplay
bears little resemblance to the novel. Unlike the novel, which features Jason Bourne as the principal character, the film centers on black ops agent Aaron Cross
(played by Jeremy Renner), an original character. In addition to Renner, the film stars Rachel Weisz and Edward Norton.
</item 30>

<item 31>
Gary Oldman
In 2004, Oldman returned to prominence when he landed a significant role in the Harry Potter film series, playing Harry Potter's godfather Sirius Black. The
following year, he starred as James Gordon in Christopher Nolan's commercially and critically successful Batman Begins, a role that he reprised in the even more
successful sequel The Dark Knight (2008) and once more in the conclusion, The Dark Knight Rises (2012). Prominent film critic Mark Kermode, in reviewing The
Dark Knight, downplayed claims that Heath Ledger's Joker was the highlight of the film, saying, ``the best performance in the film, by a mile, is Gary
Oldman's... it would be lovely to see him get a (n Academy Award) nomination because actually, he's the guy who gets kind of overlooked in all of this. ''Oldman
co-starred with Jim Carrey in the 2009 version of A Christmas Carol in which Oldman played three roles. He had a starring role in David Goyer's supernatural
thriller The Unborn, released in 2009. In 2010, Oldman co-starred with Denzel Washington in The Book of Eli.
</item 31>

<item 32>
The Bodyguard (1992 film)
Frank, Rachel, Rachel's driver Henry (Christopher Birt), Rachel's son Fletcher (DeVaughn Nixon), and her sister Nicki (Michele Lamar Richards) then travel to a
large lakefront cabin in the mountains, the home of Frank's father, Herb (Ralph Waite). The next day, Fletcher is almost killed when a bomb explodes inside the
boat he rode moments before. After finding footprints around the cabin and sabotaged automobiles, Frank realizes that Rachel's stalker has followed them. After
securing the house for the night, Frank learns that Rachel's obsessive stalker and the person trying to kill her are not the same person. Angry and drunk, Nicki
admits that during a drug - induced fit of jealousy she hired a hitman to kill Rachel, but that the letters from the stalker came before that. However, she can
not call it off because she does not know the killer's identity.
</item 32>

<item 33>
The Fate of the Furious
Tego Calderón and Don Omar reprise their roles from previous films as Tego Leo and Rico Santos, former members of Dom's team from the Dominican Republic and Rio
de Janeiro, respectively. Luke Evans reprises his role from Fast & Furious 6 (2013) as Owen Shaw, Deckard's younger brother and a former Special Air Service
(SAS) soldier who formerly opposed Dom's team in Europe, and who helps his brother in rescuing Dom's son. Kristofer Hivju appears as Connor Rhodes, Cipher's
enforcer and right - hand man. Helen Mirren makes an uncredited cameo appearance as Magdalene Shaw, the mother of Deckard and Owen Shaw.
</item 33>

<item 34>
The Spy Who Dumped Me
The Spy Who Dumped Me Theatrical release poster Directed by Susanna Fogel Produced by Brian Grazer Erica Huggins Written by Susanna Fogel David Iserson Starring
Mila Kunis Kate McKinnon Justin Theroux Sam Heughan Gillian Anderson Music by Tyler Bates Cinematography Barry Peterson Edited by Johnathan Schwartz Production
company Imagine Entertainment Lionsgate Bron Studios Distributed by Lionsgate Release date August 3, 2018 (2018 - 08 - 03) (United States) Running time 117
minutes Country United States Language English Budget $40 million Box office $72 million
</item 34>

<item 35>
San Andreas (film)
On October 14, 2013, Dwayne Johnson closed a deal to star in the film, playing the role of a helicopter pilot searching for his daughter after an earthquake. On
February 4, 2014, Alexandra Daddario joined the cast. On March 12, 2014, Carla Gugino joined the cast, reuniting with Dwayne Johnson, with whom she starred in
Race to Witch Mountain and Faster. On March 14, 2014, Game of Thrones actor Art Parkinson joined the film's cast. On April 1, 2014, Archie Panjabi joined the
earthquake film. On April 5, 2014, Todd Williams also joined the film, to play Marcus Crowlings, an old Army friend of Johnson's character. On April 15, 2014,
Colton Haynes was added to the cast of the film. On April 29, Ioan Gruffudd joined the cast of the film. Gruffudd played Daniel Reddick, a wealthy real estate
developer who is dating Johnson's character's estranged wife. On May 28, Will Yun Lee joined the cast to play Dr.
</item 35>

<item 36>
The Bourne Legacy (film)
The titular character Jason Bourne does not appear in The Bourne Legacy, because actor Matt Damon chose not to return for the fourth film, due to Paul
Greengrass not directing. Bourne is shown in pictures and mentioned by name several times throughout the film. Tony Gilroy, co-screenwriter of the first three
films, sought to continue the story of the film series without changing its key events, and parts of The Bourne Legacy take place at the same time as the
previous film, The Bourne Ultimatum (2007).
</item 36>

<item 37>
The Bourne Ultimatum (film)
The Bourne Ultimatum is a 2007 action spy film directed by Paul Greengrass loosely based on the novel of the same name by Robert Ludlum.  The screenplay was
written by Tony Gilroy, Scott Z. Burns and George Nolfi and based on a screen story of the novel by Gilroy.  The Bourne Ultimatum is the third in the Jason
Bourne film series, being preceded by The Bourne Identity (2002) and The Bourne Supremacy (2004). The fourth film, The Bourne Legacy, was released in August
2012, without the involvement of Damon, and the fifth film (a direct sequel to Ultimatum), Jason Bourne, was released in July 2016.
</item 37>

<item 38>
Gone Baby Gone
Casey Affleck -- Patrick Kenzie Michelle Monaghan -- Angie Gennaro Morgan Freeman -- Captain Jack Doyle Ed Harris -- Detective Sergeant Remy Bressant John
Ashton -- Detective Nick Poole Amy Ryan -- Helene McCready Madeline O'Brien -- Amanda McCready Amy Madigan -- Beatrice ``Bea ''McCready Titus Welliver -- Lionel
McCready Slaine -- Bubba Rogowski Edi Gathegi -- Cheese Mark Margolis -- Leon Trett Michael K. Williams -- Devin Jill Quigg -- Dottie
</item 38>

<item 39>
Bourne (film series)
Producer Frank Marshall said Universal Pictures is hoping to plan a sequel to Jason Bourne, making it the sixth Bourne film. He also stated that a sequel to The
Bourne Legacy featuring Renner's Cross is unlikely although he did not explicitly rule it out. However, in March 2017, Matt Damon cast doubt upon a sequel,
hinting that people ``might be done ''with the character.
</item 39>

<item 40>
Dominic Toretto
In The Fate of the Furious, Dom has betrayed his family and friends at the behest of a mysterious, seductive woman known as Cipher. After betraying his team to
steal an EMP device they were assigned to recover, it is revealed that Cipher -- the true mastermind behind both the attempted creation of the Nightshade device
in Fast & Furious 6 and also the near - theft of the God's Eye hacking device in Furious 7 -- has captured Elena and Dom's previously - unknown son, using them
as blackmail tools to ensure Dom's cooperation. Despite Cipher's dismissal of Dom's views on family and her access to multiple surveillance systems, Dom manages
to use his contacts to pass on a message to Magdalene Shaw, the mother of Deckard and Owen Shaw, allowing her to retrieve her sons and send them aboard Cipher's
plane via a tracking device slipped into Dom's necklace. Once the Shaws retrieve his son -- as Elena having been killed earlier for Cipher to make a point to
Dom -- Dom rejoins his team and destroys a Russian nuclear submarine Cipher was attempting to steal. Although Cipher escapes, Dom vows to protect his new son,
naming the boy Brian after his brother - in - law and best friend.
</item 40>

<item 41>
David Krumholtz
David Krumholtz (born May 15, 1978) is an American actor. He played Charlie Eppes in the CBS drama series Numb3rs. He also played Seth Goldstein in the Harold &
Kumar film series and Bernard the Elf in the Santa Clause film series.
</item 41>

<item 42>
List of The Blacklist characters
Brian Dennehy as Dominic Wilkinson, Katarina's father and Liz's birth grandfather who blamed Reddington. He tasked Dom in hiding a box containing a key for an
island off the coast of Brunei. Red explained he was trying to avoid coming back to Dom after the first time because of both the war with Kaplan and his need to
protect Dom. He tells Dom that if he does n't return alive and Kaplan kills him, Red asks Dom to find Liz and tell the truth about him being her grandfather. In
``The Invisible Hand '', after Liz questions him about his involvement as a Soviet spy, he calls Red to inform him that she is getting closer to the truth and
that he needs to tell her soon.
</item 42>

<item 43>
Jesse Stone: Lost in Paradise
Tom Selleck as Jesse Stone Mackenzie Foy as Jenny Luke Perry as Richard, the ``Boston Ripper ''Leslie Hope as Lt. Sydney Greenstreet William Devane as Dr. Dix
William Sadler as Gino Fish Amelia Rose Blaire as Charlotte / Amelia Hope Gloria Reuben as Thelma Gleffey Al Sapienza as Bruce Davies Tara Yelland as Mavis
Davies Alex Carter as Detective Dan Leary Christine Tizzard as Amanda Kohl Sudduth as Luther`` Suitcase'' Simpson Kerri Smith as Sister Mary John Ned the Dog as
Steve
</item 43>

<item 44>
13 Hours: The Secret Soldiers of Benghazi
On January 14, 2015, John Krasinski was cast in the film, to play one of the lead roles, a former US Navy SEAL. On February 3, Pablo Schreiber also signed on to
star in the film, playing Kris "Tanto" Paronto, one of the six-man security team. On February 6, James Badge Dale was set to star, as the leader of the security
team. Max Martini was cast as another member of the security team on February 17, 2015. David Denman signed on to star in the film on March 3, 2015, playing
Boon, an elite sniper. On March 5, 2015, THR reported that Dominic Fumusa also signed on, to play John "Tig" Tiegen, one of the members of the security team,
who is also a former Marine with weapons expertise. Freddie Stroma was added to the cast on March 17, 2015 to play the role of an undercover CIA officer in
Libya. On May 7, 2015, Toby Stephens was set to play Glen "Bub" Doherty, another of the security team members.
</item 44>

<item 45>
Brandon Walker
Brandon Walker is a fictional character on the NBC soap opera Days of Our Lives. He was played by Matt Cedeño from 1999 to 2003 and again in 2004 and 2005. He
is Nicole and Taylor Walker's half - brother. His mother Fay Walker had an affair with Commander Abe Carver while she was married to Paul Mendez.
</item 45>

<item 46>
Karl Urban
Karl - Heinz Urban (born 7 June 1972) is a New Zealand actor. He has played Julius Caesar and Cupid in Xena: Warrior Princess and Hercules: The Legendary
Journeys, Éomer in the second and third installments of Peter Jackson's The Lord of the Rings trilogy, Munder in Ghost Ship, Kirill in The Bourne Supremacy,
Black Hat in Priest, John Grimm in Doom, William Cooper in Red, Gavin in Pete's Dragon, Vincent in The Loft, Vaako in the second and third installments of the
Riddick film series, Dr. Leonard ``Bones ''McCoy in Star Trek, Star Trek Into Darkness and Star Trek Beyond, and Judge Dredd in Dredd. He won acclaim for his
performances in New Zealand films The Price of Milk and Out of the Blue. He also played the main character John Kennex in the short - lived television series
Almost Human. He plays Skurge in the 2017 Marvel Studios film Thor: Ragnarok.
</item 46>

<item 47>
The Bourne Legacy (film)
The Bourne Legacy is a 2012 American action thriller film directed by Tony Gilroy, and is the fourth installment in the series of films adapted from the Jason
Bourne novels originated by Robert Ludlum and continued by Eric Van Lustbader, being preceded by The Bourne Identity (2002), The Bourne Supremacy (2004), and
The Bourne Ultimatum (2007). Although this film has the same title as Van Lustbader's first Bourne novel, The Bourne Legacy, the actual screenplay bears little
resemblance to the novel. Unlike the novel, which features Jason Bourne as the principal character, the film centers on black ops agent Aaron Cross (played by
Jeremy Renner), an original character. In addition to Renner, the film stars Rachel Weisz and Edward Norton.
</item 47>

<item 48>
The Bourne Supremacy
The Bourne Supremacy is the second Jason Bourne novel written by Robert Ludlum, first published in 1986. It is the sequel to Ludlum's bestseller "The Bourne
Identity" (1980) and precedes Ludlum's final Bourne novel, "The Bourne Ultimatum" (1990).
</item 48>

<item 49>
Jareb Dauplaise
Jareb Dauplaise (born March 18, 1979) is an American actor. He played Wayne in "The Suite Life of Zack & Cody". He has also appeared in a commercial for the
restaurant El Pollo Loco. Dauplaise stars in the film "The Prankster", playing Blotto.
</item 49>

<item 50>
Dennis the Menace (film)
Mason Gamble as Dennis Mitchell, a mischievous 5 - year - old boy Walter Matthau as George Wilson, a neighbor and Martha's husband Joan Plowright as Martha
Wilson, George's wife Christopher Lloyd as Switchblade Sam, a burglar Robert Stanton as Henry Mitchell, Alice's husband and Dennis' father Lea Thompson as Alice
Mitchell, Henry's wife and Dennis' mother Amy Sakasitz as Margaret Wade, Dennis' friend Kellen Hathaway as Joey McDonald, Dennis' friend Paul Winfield as Chief
of Police Ben Stein as Boss (only as a cameo shot at a meeting) Natasha Lyonne as Polly Devin Ratray as Mickey Hank Johnston as Gunther Beckman Melinda Mullins
as Andrea Billie Bird as Edith Butterwell Bill Erwin as Edward Little Arnold Stang as the Photographer Jeannie Russell as Neighbor
</item 50>
=== END ITEM id=24eeedaf81f3f99d ===

=== ITEM id=578116a3af50d24d ===
Gold sentences and facts:
Sentence 0: At the University of Arizona, where records have been kept since 1894, the record maximum temperature was 115 °F (46 °C) on June 19, 1960, and July 28, 1995, and the record minimum temperature was 6 °F (−14 °C) on January 7, 1913. There are an average of 150.1 days annually with highs of 90 °F (32 °C) or higher and an average of 26.4 days with lows reaching or below the freezing mark. Average annual precipitation is 11.15 in (283 mm). There is an average of 49 days with measurable precipitation. The wettest year was 1905 with 24.17 in (614 mm) and the driest year was 1924 with 5.07 in (129 mm). The most precipitation in one month was 7.56 in (192 mm) in July 1984. The most precipitation in 24 hours was 4.16 in (106 mm) on October 1, 1983. Annual snowfall averages 0.7 in (1.8 cm). The most snow in one year was 7.2 in (18 cm) in 1987. The most snow in one month was 6.0 in (15 cm) in January 1898 and March 1922.
  Fact 0.0: The University of Arizona has kept weather records since 1894.
  Fact 0.1: The record maximum temperature at the University of Arizona was 115 °F (46 °C), set on June 19, 1960, and on July 28, 1995.
  Fact 0.2: The record minimum temperature at the University of Arizona was 6 °F (−14 °C), set on January 7, 1913.
  Fact 0.3: The University of Arizona has an average of 150.1 days annually with highs of 90 °F (32 °C) or higher.
  Fact 0.4: The University of Arizona has an average of 26.4 days with lows reaching or below the freezing mark.
  Fact 0.5: Average annual precipitation at the University of Arizona is 11.15 in (283 mm).
  Fact 0.6: The University of Arizona has an average of 49 days with measurable precipitation.
  Fact 0.7: The wettest year at the University of Arizona was 1905, with 24.17 in (614 mm).
  Fact 0.8: The driest year at the University of Arizona was 1924, with 5.07 in (129 mm).
  Fact 0.9: The most precipitation in one month at the University of Arizona was 7.56 in (192 mm), in July 1984.
  Fact 0.10: The most precipitation in 24 hours at the University of Arizona was 4.16 in (106 mm), on October 1, 1983.
  Fact 0.11: Annual snowfall at the University of Arizona averages 0.7 in (1.8 cm).
  Fact 0.12: The most snow in one year at the University of Arizona was 7.2 in (18 cm), in 1987.
  Fact 0.13: The most snow in one month at the University of Arizona was 6.0 in (15 cm), in January 1898 and in March 1922.
Sentence 1: Drexel Heights is a census-designated place (CDP) in Pima County, Arizona, United States. The population was 27,749 at the 2010 census.
  Fact 1.0: Drexel Heights is a census-designated place (CDP) in Pima County, Arizona, United States.
  Fact 1.1: Drexel Heights had a population of 27,749 at the 2010 census.
Sentence 2: Pima County Natural Resources, Parks and Recreation is the agency within Pima County, Arizona that manages the natural resources, parks, and recreation offerings within Pima County including Tucson, AZ.
  Fact 2.0: Pima County Natural Resources, Parks and Recreation is the agency within Pima County, Arizona.
  Fact 2.1: Pima County Natural Resources, Parks and Recreation manages the natural resources, parks, and recreation offerings within Pima County.
  Fact 2.2: Tucson, AZ is included within Pima County.

Retrieved items:
<item 1>
Atlantic City, New Jersey
At the 2010 United States Census, there were 39,558 people, 15,504 households, and 8,558 families residing in the city. The population density was 3,680.8 per
square mile (1,421.2/km2). There were 20,013 housing units at an average density of 1,862.2 per square mile (719.0/km2). The racial makeup of the city was
26.65% (10,543) White, 38.29% (15,148) Black or African American, 0.61% (242) Native American, 15.55% (6,153) Asian, 0.05% (18) Pacific Islander, 14.03% (5,549)
from other races, and 4.82% (1,905) from two or more races. Hispanics or Latinos of any race were 30.45% (12,044) of the population.
</item 1>

<item 2>
Philadelphia
Historically, Philadelphia sourced its water by the Fairmount Water Works, the nation's first major urban water supply system. In 1909, Water Works was
decommissioned as the city transitioned to modern sand filtration methods. Today, the Philadelphia Water Department (PWD) provides drinking water, wastewater
collection, and stormwater services for Philadelphia, as well as surrounding counties. PWD draws about 57 percent of its drinking water from the Delaware River
and the balance from the Schuylkill River. The public wastewater system consists of three water pollution control plants, 21 pumping stations, and about 3,657
miles of sewers. A 2007 investigation by the Environmental Protection Agency found elevated levels of Iodine-131 in the city's potable water.[citation needed]
In 2012, the EPA's readings discovered that the city had the highest readings of I-131 in the nation. The city campaigned against an Associated Press report
that the high levels of I-131 were the results of local gas drilling in the Upper Delaware River.[citation needed]
</item 2>

<item 3>
Plymouth
Typically, the warmest day of the year (1971–2000) will achieve a temperature of 26.6 °C (80 °F), although in June 1976 the temperature reached 31.6 °C (89 °F),
the site record. On average, 4.25 days of the year will report a maximum temperature of 25.1 °C (77 °F) or above. During the winter half of the year, the
coldest night will typically fall to −4.1 °C (25 °F) although in January 1979 the temperature fell to −8.8 °C (16 °F). Typically, 18.6 nights of the year will
register an air frost.
</item 3>

<item 4>
Plymouth
Rainfall tends to be associated with Atlantic depressions or with convection. The Atlantic depressions are more vigorous in autumn and winter and most of the
rain which falls in those seasons in the south-west is from this source. Average annual rainfall is around 980 millimetres (39 in). November to March have the
highest mean wind speeds, with June to August having the lightest winds. The predominant wind direction is from the south-west.
</item 4>

<item 5>
Drexel Heights, Arizona
Drexel Heights is a census-designated place (CDP) in Pima County, Arizona, United States. The population was 27,749 at the 2010 census.
</item 5>

<item 6>
New York City
In the warmer months, the dew point, a measure of atmospheric moisture, ranges from 57.3 °F (14.1 °C) in June to 62.0 °F (16.7 °C) in August. Extreme
temperatures have ranged from −15 °F (−26 °C), recorded on February 9, 1934, up to 106 °F (41 °C) on July 9, 1936.
</item 6>

<item 7>
Geography of the United States
In central portions of the U.S., tornadoes are more common than anywhere else on Earth and touch down most commonly in the spring and summer. Deadly and
destructive hurricanes occur almost every year along the Atlantic seaboard and the Gulf of Mexico. The Appalachian region and the Midwest experience the worst
floods, though virtually no area in the U.S. is immune to flooding. The Southwest has the worst droughts; one is thought to have lasted over 500 years and to
have hurt Ancestral Pueblo peoples. The West is affected by large wildfires each year.
</item 7>

<item 8>
Philadelphia
The January daily average is 33.0 °F (0.6 °C), though, in a normal winter, the temperature frequently rises to 50 °F (10 °C) during thaws and dips to 10 °F (−12
°C) for 2 or 3 nights. July averages 78.1 °F (25.6 °C), although heat waves accompanied by high humidity and heat indices are frequent; highs reach or exceed 90
°F (32 °C) on 27 days of the year. The average window for freezing temperatures is November 6 thru April 2, allowing a growing season of 217 days. Early fall
and late winter are generally dry; February's average of 2.64 inches (67 mm) makes it the area's driest month. The dewpoint in the summer averages between 59.1
°F (15 °C) to 64.5 °F (18 °C).
</item 8>

<item 9>
Atlantic City, New Jersey
Summers are typically warm and humid with a July daily average of 75.6 °F (24.2 °C). During this time, the city gets a sea breeze off the ocean that often makes
daytime temperatures much cooler than inland areas, making Atlantic City a prime place for beating the summer heat from June through September. Average highs
even just a few miles west of Atlantic City exceed 85 °F (29 °C) in July. Near the coast, temperatures reach or exceed 90 °F (32 °C) on an average of only 6.8
days a year, but this reaches 21 days at nearby Atlantic City Int'l.[a] Winters are cool, with January averaging 35.5 °F (2 °C). Spring and autumn are erratic,
although they are usually mild with low humidity. The average window for freezing temperatures is November 20 to March 25, allowing a growing season of 239
days. Extreme temperatures range from −9 °F (−23 °C) on February 9, 1934 to 104 °F (40 °C) on August 7, 1918.[b]
</item 9>

<item 10>
Richhill Township, Greene County, Pennsylvania
Richhill Township is a township in Greene County, Pennsylvania, United States. The population was 896 at the 2010 census, down from 1,062 at the 2000 census.
Ryerson Station State Park is a Pennsylvania state park on Duke Lake in the township.
</item 10>
=== END ITEM id=578116a3af50d24d ===
