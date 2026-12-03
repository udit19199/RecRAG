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

This file has 1 items.

=== ITEM id=ca1a142870456481 ===
Gold sentences and facts:
Sentence 0: The Indonesia–Timor Leste Commission on Truth and Friendship was a truth commission established jointly by the governments of Indonesia and East Timor in August 2005. The commission was officially created to investigate acts of violence that occurred around the independence referendum held in East Timor in 1999 and sought to find the "conclusive truth" behind the events. After holding private hearings and document reviews, the commission handed in the final report on July 15, 2008 to the presidents of both nations, and was fully endorsed by Indonesian President Susilo Bambang Yudhoyono, providing the first acknowledgement by the government of Indonesia of the human rights violations committed by state institutions in Timor. The commission is notable for being the first modern truth commission to be bilateral.
  Fact 0.0: The Indonesia–Timor Leste Commission on Truth and Friendship was a truth commission.
  Fact 0.1: The Indonesia–Timor Leste Commission on Truth and Friendship was established jointly by the governments of Indonesia and East Timor.
  Fact 0.2: The commission was established in August 2005.
  Fact 0.3: The commission was officially created to investigate acts of violence that occurred around the 1999 independence referendum held in East Timor.
  Fact 0.4: The commission sought to find the 'conclusive truth' behind those events.
  Fact 0.5: The commission held private hearings and document reviews.
  Fact 0.6: The commission handed in its final report on July 15, 2008.
  Fact 0.7: The commission gave its final report to the presidents of both nations.
  Fact 0.8: The final report was fully endorsed by Indonesian President Susilo Bambang Yudhoyono.
  Fact 0.9: The final report provided the first acknowledgement by the government of Indonesia of human rights violations committed by state institutions in Timor.
  Fact 0.10: The commission is notable for being the first modern truth commission to be bilateral.
Sentence 1: Jenggawah District is a district in southern Jember Regency, Indonesia which has a small hill in the center of district.
  Fact 1.0: Jenggawah District is a district in southern Jember Regency, Indonesia.
  Fact 1.1: Jenggawah District has a small hill in the center of the district.
Sentence 2: Democratic Republic of Timor - Leste Repúblika Demokrátika Timór Lorosa'e (Tetum) República Democrática de Timor - Leste (Portuguese) Flag Coat of arms Motto: Unidade, Acção, Progresso (Portuguese) Unidade, Asaun, Progresu (Tetum) (English: ``Unity, Action, Progress '') Anthem: Pátria (Portuguese) (English:`` Fatherland'') Capital and largest city Dili 8 ° 20 ′ S 125 ° 20 ′ E ﻿ / ﻿ 8.34 ° S 125.34 ° E ﻿ / - 8.34; 125.34 Coordinates: 8 ° 20 ′ S 125 ° 20 ′ E ﻿ / ﻿ 8.34 ° S 125.34 ° E ﻿ / - 8.34; 125.34 Official languages Tetum Portuguese National languages 15 languages (show) Atauru Baikeno Bekais Bunak Fataluku Galoli Habun Idalaka Kawaimina Kemak Makalero Makasae Makuva Mambai Tokodede Religion (2010) 96.9% Roman Catholic 3.1% other religions Demonym East Timorese Timorese Maubere (informal) Government Unitary semi-presidential constitutional republic President Francisco Guterres Prime Minister Mari Alkatiri Legislature National Parliament Formation Portuguese Timor 16th century Independence declared 28 November 1975 Annexation by Indonesia 17 July 1976 Administered by UNTAET 25 October 1999 Independence restored 20 May 2002 Area Total 15,410 km (5,950 sq mi) (154th) Water (%) negligible Population 2015 census 1,167,242 Density 78 / km (202.0 / sq mi) GDP (PPP) 2017 estimate Total $4.567 billion Per capita $5,479 (148th) GDP (nominal) 2014 estimate Total $2.498 billion Per capita $3,330 HDI (2015) 0.605 medium 133rd Currency United States Dollar (USD) Time zone (UTC + 9) Drives on the left Calling code + 670 ISO 3166 code TL Internet TLD. tl Website timor-leste.gov.tl Fifteen further ``national languages ''are recognised by the Constitution. Centavo coins also used.. tp has been phased out.
  Fact 2.0: The Democratic Republic of Timor-Leste's Tetum name is Repúblika Demokrátika Timór Lorosa'e.
  Fact 2.1: The Democratic Republic of Timor-Leste's Portuguese name is República Democrática de Timor-Leste.
  Fact 2.2: The motto is Unidade, Acção, Progresso (Portuguese) or Unidade, Asaun, Progresu (Tetum), meaning 'Unity, Action, Progress' in English.
  Fact 2.3: The anthem is Pátria, meaning 'Fatherland' in English.
  Fact 2.4: The capital and largest city is Dili.
  Fact 2.5: Dili is located at 8°20′S 125°20′E (8.34°S 125.34°E).
  Fact 2.6: The official languages are Tetum and Portuguese.
  Fact 2.7: There are 15 national languages: Atauru, Baikeno, Bekais, Bunak, Fataluku, Galoli, Habun, Idalaka, Kawaimina, Kemak, Makalero, Makasae, Makuva, Mambai, and Tokodede.
  Fact 2.8: In 2010, 96.9% of the religion was Roman Catholic and 3.1% were other religions.
  Fact 2.9: The demonyms are East Timorese, Timorese, and Maubere (informal).
  Fact 2.10: The government is a unitary semi-presidential constitutional republic.
  Fact 2.11: The President is Francisco Guterres.
  Fact 2.12: The Prime Minister is Mari Alkatiri.
  Fact 2.13: The legislature is the National Parliament.
  Fact 2.14: Formation began with Portuguese Timor in the 16th century.
  Fact 2.15: Independence was declared on 28 November 1975.
  Fact 2.16: Timor-Leste was annexed by Indonesia on 17 July 1976.
  Fact 2.17: Timor-Leste was administered by UNTAET from 25 October 1999.
  Fact 2.18: Independence was restored on 20 May 2002.
  Fact 2.19: The total area is 15,410 km² (5,950 sq mi), ranked 154th.
  Fact 2.20: The water percentage of the area is negligible.
  Fact 2.21: The 2015 census population was 1,167,242.
  Fact 2.22: The density is 78 per km² (202.0 per sq mi).
  Fact 2.23: The 2017 estimate of total GDP (PPP) is $4.567 billion.
  Fact 2.24: The 2017 estimate of per capita GDP (PPP) is $5,479, ranked 148th.
  Fact 2.25: The 2014 estimate of total nominal GDP is $2.498 billion.
  Fact 2.26: The 2014 estimate of per capita nominal GDP is $3,330.
  Fact 2.27: The HDI in 2015 was 0.605, medium, ranked 133rd.
  Fact 2.28: The currency is the United States Dollar (USD).
  Fact 2.29: The time zone is UTC+9.
  Fact 2.30: The country drives on the left.
  Fact 2.31: The calling code is +670.
  Fact 2.32: The ISO 3166 code is TL.
  Fact 2.33: The internet TLD is .tl.
  Fact 2.34: The website is timor-leste.gov.tl.
  Fact 2.35: Fifteen further national languages are recognised by the Constitution.
  Fact 2.36: Centavo coins are also used.
  Fact 2.37: .tp has been phased out.

Retrieved items:
<item 1>
Modern history
In 1912, the Republic of China was established and Sun Yat-sen was inaugurated in Nanjing as the first Provisional President. But power in Beijing already had
passed to Yuan Shikai, who had effective control of the Beiyang Army, the most powerful military force in China at the time. To prevent civil war and possible
foreign intervention from undermining the infant republic, leaders agreed to Army's demand that China be united under a Beijing government. On March 10, in
Beijing, Shikai was sworn in as the second Provisional President of the Republic of China.
</item 1>

<item 2>
Jeffrey Peterson
Philippines Society, a Washington, D.C. based private sector initiative chaired by U.S. Ambassador John Negroponte and former AIG Chairman Maurice "Hank"
Greenberg. A prominent picture of Peterson with Benigno Aquino III, former President of the Philippines, was set at the Malacañang Palace and featured in a 2017
print publication.According to Maricopa County's property records, Peterson owned a residence in the same condominium as Arizona Senator John McCain.
</item 2>

<item 3>
United Nations Security Council Resolution 1264
United Nations Security Council resolution 1264, adopted unanimously on 15 September 1999, after recalling previous resolutions on East Timor (Timor-Leste), the
Council authorised the establishment of the multinational International Force for East Timor (INTERFET) to restore peace and security in the territory,
facilitate humanitarian assistance and protect the United Nations Mission in East Timor (UNAMET).
</item 3>

<item 4>
Signing of the United States Declaration of Independence
The signing of the United States Declaration of Independence occurred primarily on August 2, 1776 at the Pennsylvania State House, Independence Hall in
Philadelphia, Pennsylvania. The 56 delegates to the Second Continental Congress represented the 13 former colonies which had declared themselves the ``United
States of America, ''and they endorsed the Declaration of Independence which the Congress had approved on July 4, 1776. The Declaration proclaimed that the
former Thirteen Colonies then at war with Great Britain were now a sovereign, independent nation and thus no longer a part of the British Empire. The signers'
names are grouped by state, with the exception of President of the Continental Congress John Hancock; the states are arranged geographically from north to
south.
</item 4>

<item 5>
Pacific War
The official policy of the U.S. Government is that Thailand was not an ally of the Axis, and that the United States was not at war with Thailand. The policy of
the U.S. Government ever since 1945 has been to treat Thailand not as a former enemy, but rather as a country which had been forced into certain actions by
Japanese blackmail, before being occupied by Japanese troops. Thailand has been treated by the United States in the same way as such other Axis-occupied
countries as Belgium, Czechoslovakia, Denmark, Greece, Norway, Poland, and the Netherlands.
</item 5>

<item 6>
Mohamed Kakay
Alhaji Mohamed Kakay is a Sierra Leonean politician who is a member of parliament of Sierra Leone representing his hometown of Koinadugu District, one of the
five districts that make up the Northern Province. Kakay is from the Mandingo ethnic group.
</item 6>

<item 7>
Kenya
Kenya is a presidential representative democratic republic. The president is both the head of state and head of government, and of a multi-party system.
Executive power is exercised by the government. Legislative power is vested in both the government and the National Assembly and the Senate. The Judiciary is
independent of the executive and the legislature. There was growing concern especially during former president Daniel arap Moi's tenure that the executive was
increasingly meddling with the affairs of the judiciary.Kenya has a high degree of corruption according to Transparency International's Corruption Perception
Index (CPI), a metric which attempts to gauge the prevalence of public sector corruption in various countries. In 2012, the nation placed 139th out of 176 total
countries in the CPI, with a score of 27/100. However, there are several rather significant developments with regards to curbing corruption from the Kenyan
government, for instance, the establishment of a new and independent Ethics and Anti-Corruption Commission (EACC).
</item 7>

<item 8>
Sino-Indonesian Dual Nationality Treaty
The Sino-Indonesian Dual Nationality Treaty was a bilateral agreement between the People's Republic of China and the Republic of Indonesia that forced Chinese
Indonesians with dual nationality of both countries to choose citizenship of just one. It was signed by Zhou Enlai, Premier and Foreign Minister of China, and
Sunario, Foreign Minister of Indonesia, on 22 April 1955 during the Asian–African Conference in Bandung. Following ratification by both parties, the treaty came
into force on 20 January 1960 after an exchange of the instruments of ratification in Beijing.
</item 8>

<item 9>
President's rule
The article was used for the first time in Uttar Pradesh 1954. It was also used in the state of Patiala and East Punjab States Union (PEPSU) and during the
Vimochana Samaram to dismiss the democratically elected Communist state government of Kerala on 31 July 1959. In the 1970s and 1980s, it was common for the
central government to dismiss state governments led by opposition parties. The Indira Gandhi regime and post-emergency Janata Party were noted for this
practice. Indira Gandhi's government between 1966 and 1977 is known to have imposed President's rule 39 times in different states. Similarly, the Janata Party
which came to power after the emergency issued President's rule in 9 states which were ruled by Congress.
</item 9>

<item 10>
Vangjush Dako
Vangjush Dako is the current mayor of the city of Durrës, Albania. He was elected to the post following the February 2007 local elections. He is a member of the
Socialist Party of Albania.
</item 10>

<item 11>
Josip Broz Tito
On 7 April 1963, the country changed its official name to the Socialist Federal Republic of Yugoslavia. Reforms encouraged private enterprise and greatly
relaxed restrictions on freedom of speech and religious expression. Tito subsequently went on a tour of the Americas. In Chile, two government ministers
resigned over his visit to that country. In the autumn of 1960 Tito met President Dwight D. Eisenhower at the United Nations General Assembly meeting. Tito and
Eisenhower discussed a range of issues from arms control to economic development. When Eisenhower remarked that Yugoslavia's neutralism was "neutral on his
side", Tito replied that neutralism did not imply passivity but meant "not taking sides".
</item 11>

<item 12>
Geng Jimao
Geng Jimao or Keng Chi-mao (; died 1671) was a Chinese prince and military leader, inheriting the title of "Jingnan Prince" (Jingnan wang [靖南王] meaning "Prince
who pacifies the South") from his father Geng Zhongming, along with his lands, and passing it on, in his turn to his son Geng Jingzhong.
</item 12>

<item 13>
East Jersey
The Province of East Jersey, along with the Province of West Jersey, between 1674 and 1702 in accordance with the Quintipartite Deed were two distinct political
divisions of the Province of New Jersey, which became the U.S. state of New Jersey. The two provinces were amalgamated in 1702. East Jersey's capital was
located at Perth Amboy. Determination of an exact location for a border between West Jersey and East Jersey was often a matter of dispute.
</item 13>

<item 14>
Jenggawah, Jember
Jenggawah District is a district in southern Jember Regency, Indonesia which has a small hill in the center of district.
</item 14>

<item 15>
President of the Continental Congress
Fourteen men served as president of Congress. The first was Peyton Randolph, who was elected on September 5, 1774. The last president, Cyrus Griffin, resigned
in November 1788. President John Hancock is remembered for his large, bold signature on the Declaration of Independence, which was adopted and signed during his
presidency.
</item 15>

<item 16>
Namibia
The Namibian Constitution adopted in February 1990 incorporated protection for human rights, compensation for state expropriations of private property, an
independent judiciary and an executive presidency (the constituent assembly became the national assembly). The country officially became independent on 21 March
1990. Sam Nujoma was sworn in as the first President of Namibia watched by Nelson Mandela (who had been released from prison the previous month) and
representatives from 147 countries, including 20 heads of state. Walvis Bay was ceded to Namibia in 1994 upon the end of Apartheid in South Africa.[citation
needed]
</item 16>

<item 17>
States and federal territories of Malaysia
Eleven states and two federal territories are located on the Malay Peninsula, collectively called Peninsular Malaysia (Semenanjung Malaysia) or West Malaysia.
Two states  are on the island of Borneo, and the remaining one federal territory consists of islands offshore of Borneo; they are collectively referred to as
East Malaysia or Malaysian Borneo. Out of the 13 states in Malaysia, 9 are hereditary monarchies.
</item 17>

<item 18>
Independence Day (United States)
Coincidentally, both John Adams and Thomas Jefferson, the only signers of the Declaration of Independence later to serve as Presidents of the United States,
died on the same day: July 4, 1826, which was the 50th anniversary of the Declaration. Although not a signer of the Declaration of Independence, James Monroe,
another Founding Father who was elected as President, also died on July 4, 1831. He was the third President in a row who died on the anniversary of
independence. Calvin Coolidge, the 30th President, was born on July 4, 1872; so far he is the only U.S. President to have been born on Independence Day.
</item 18>

<item 19>
Marshall Islands
Major religious groups in the Republic of the Marshall Islands include the United Church of Christ (formerly Congregational), with 51.5% of the population; the
Assemblies of God, 24.2%; the Roman Catholic Church, 8.4%; and The Church of Jesus Christ of Latter-day Saints (Mormons), 8.3%; Also represented are Bukot Nan
Jesus (also known as Assembly of God Part Two), 2.2%; Baptist, 1.0%; Seventh-day Adventists, 0.9%; Full Gospel, 0.7%; and the Baha'i Faith, 0.6%; Persons
without any religious affiliation account for a very small percentage of the population. There is also a small community of Ahmadiyya Muslims based in Majuro,
with the first mosque opening in the capital in September 2012.
</item 19>

<item 20>
Mali
Until the military coup of 22 March 2012 and a second military coup in December 2012, Mali was a constitutional democracy governed by the Constitution of 12
January 1992, which was amended in 1999. The constitution provides for a separation of powers among the executive, legislative, and judicial branches of
government. The system of government can be described as "semi-presidential". Executive power is vested in a president, who is elected to a five-year term by
universal suffrage and is limited to two terms.
</item 20>

<item 21>
East Timor
Democratic Republic of Timor - Leste Repúblika Demokrátika Timór Lorosa'e (Tetum) República Democrática de Timor - Leste (Portuguese) Flag Coat of arms Motto:
Unidade, Acção, Progresso (Portuguese) Unidade, Asaun, Progresu (Tetum) (English: ``Unity, Action, Progress '') Anthem: Pátria (Portuguese) (English:``
Fatherland'') Capital and largest city Dili 8 ° 20 ′ S 125 ° 20 ′ E ﻿ / ﻿ 8.34 ° S 125.34 ° E ﻿ / - 8.34; 125.34 Coordinates: 8 ° 20 ′ S 125 ° 20 ′ E ﻿ / ﻿ 8.34
° S 125.34 ° E ﻿ / - 8.34; 125.
</item 21>

<item 22>
Nanjing
As the center of the empire, early-Ming Nanjing had worldwide connections. It was home of the admiral Zheng He, who went to sail the Pacific and Indian Oceans,
and it was visited by foreign dignitaries, such as a king from Borneo (Boni 渤泥), who died during his visit to China in 1408. The Tomb of the King of Boni, with
a spirit way and a tortoise stele, was discovered in Yuhuatai District (south of the walled city) in 1958, and has been restored.
</item 22>

<item 23>
Pangi Territory
Pangi Territory is an administrative area in Maniema Province of the Democratic Republic of the Congo. The headquarters is the town of Pangi.
</item 23>

<item 24>
Daniel Poling
Daniel Joseph Poling (born October 3, 1954 in Parkersburg, West Virginia) is an American politician and a Democratic member of the West Virginia House of
Delegates representing District 10 since his January 2007 appointment by West Virginia Governor Joe Manchin to fill the vacancy caused by the resignation of
Representative J. D. Beane.
</item 24>

<item 25>
Johan Ferrier
Johan Henri Eliza Ferrier (12 May 1910 – 4 January 2010) was a Surinamese politician who served as the 1st President of Suriname from 25 November 1975 to 13
August 1980. He was that country's last governor before independence, from 1968 to 1975, and first president after it gained independence from the Netherlands.
</item 25>

<item 26>
Prime minister
This contrasts with the presidential system, in which the president (or equivalent) is both the head of state and the head of the government. In some
presidential or semi-presidential systems, such as those of France, Russia or South Korea, the prime minister is an official generally appointed by the
president but usually approved by the legislature and responsible for carrying out the directives of the president and managing the civil service. The head of
government of the People's Republic of China is referred to as the Premier of the State Council and the premier of the Republic of China (Taiwan) is also
appointed by the president, but requires no approval by the legislature.
</item 26>

<item 27>
Qingjian Group
In the Philippines, Qingjian has performed construction work funded by the Millennium Challenge Corporation, a US government foreign aid agency. It has won two
of four construction contract packages under the Millennium Challenge Corporation's road building program. As a joint venture with Mac Builders,it won contract
package 3 worth P2.46 to rehabilitate 64.58 kilometers of road from San Julian to Balangkayan in Eastern Samar and rehabilitate 17 bridges. Later on, Qingjian
was awarded in 2013, contract package 2 worth P2.5 billion for the rehabilitation of a 63.68-kilometer road in Eastern Samar.
</item 27>

<item 28>
Guinea-Bissau
On the evening of 12 April 2012, members of the country's military staged a coup d'état and arrested the interim president and a leading presidential candidate.
Former vice chief of staff, General Mamadu Ture Kuruma, assumed control of the country in the transitional period and started negotiations with opposition
parties.
</item 28>

<item 29>
GEPetrol
GEPetrol is the national oil company of the Equatorial Guinea. The company was founded in 2002 after the writing of a presidential decree. The company reports
to the Ministry of Mines, Industry and Energy. GEPetrol's director is Antonio Engonga Oburu. The company maintains offices in Malabo and in London.
</item 29>

<item 30>
Myanmar
According to Pew Research, 7% of the population identifies as Christian; 4% as Muslim; 1% follows traditional animistic beliefs; and 2% follow other religions,
including Mahayana Buddhism, Hinduism, and East Asian religions. However, according to a US State Department's 2010 international religious freedom report,
official statistics are alleged to underestimate the non-Buddhist population. Independent researchers put the Muslim population at 6 to 10% of the
population[citation needed]. Jehovah's Witnesses have been present since 1914 and have about 80 congregations around the country and a branch office in Yangon
publishing in 16 languages. A tiny Jewish community in Rangoon had a synagogue but no resident rabbi to conduct services.
</item 30>

<item 31>
Myanmar
Myanmar has received extensive military aid from China in the past Myanmar has been a member of ASEAN since 1997. Though it gave up its turn to hold the ASEAN
chair and host the ASEAN Summit in 2006, it chaired the forum and hosted the summit in 2014. In November 2008, Myanmar's political situation with neighbouring
Bangladesh became tense as they began searching for natural gas in a disputed block of the Bay of Bengal. Controversy surrounding the Rohingya population also
remains an issue between Bangladesh and Myanmar.
</item 31>

<item 32>
Madagascar
The High Constitutional Court observed in its decision that, in the absence of a language law, French still had the character of an official language.In the
Constitution of 2007, Malagasy remained the national language while official languages were reintroduced: Malagasy, French, and English. English was removed as
an official language from the constitution approved by voters in the November 2010 referendum. The outcome of the referendum, and its consequences for official
and national language policy, are not recognized by the political opposition, who cite lack of transparency and inclusiveness in the way the election was
organized by the High Transitional Authority.
</item 32>

<item 33>
Egypt
On 18 January 2014, the interim government successfully institutionalised a more secular constitution. The president is elected to a four-year term and may
serve 2 terms. The parliament may impeach the president. Under the constitution, there is a guarantee of gender equality and absolute freedom of thought. The
military retains the ability to appoint the national Minister of Defence for the next 8 years. Under the constitution, political parties may not be based on
"religion, race, gender or geography".
</item 33>

<item 34>
States of Nigeria
Date Events Map 1960 - 1963 At the time of independence in 1960, Nigeria was a Federal State of three Regions: Northern, Western, and Eastern. Additionally,
provinces, which were a legacy of colonial times, remained extant until they were abolished in 1976. 1963 - 1967 In 1963, two provinces were detached from the
Western Region to form the new Mid-Western Region. 1967 - 1976 In 1967, the regions were replaced by 12 states due to a military decree; only the former
Mid-Western Region escaped division, and formed a single state following the restructuring. From 1967 to 1970 the areas of Mid-Western State and the Eastern
Region attempted to secede, as a nation called Biafra during the Nigerian civil war. 1976 - 1987 In 1976, seven new states were created, making 19 altogether.
1987 - 1991 During this period, there were 21 states and later, Abuja, the Federal Capital Territory. 1991 - 1996 During this period, there were 30 states and
the Federal Capital Territory.
</item 34>

<item 35>
Pegangsaan, Menteng
Pegangsaan is an administrative village in the Menteng district of Indonesia. It has a postal code of 10320. This administrative village is also known as the
location of the house where the Proclamation of Indonesian Independence was read.
</item 35>

<item 36>
West Pakistan
The office of Governor of West Pakistan was a largely ceremonial position but later Governors wielded some executive powers as well. The first Governor was
Mushtaq Ahmed Gurmani, who was also the last Governor of West Punjab. Ayub Khan abolished the Governor's office and instead established the Martial Law
Administrator of West Pakistan (MLA West).
</item 36>

<item 37>
Dwight D. Eisenhower
In late 1954, Gen. J. Lawton Collins was made ambassador to "Free Vietnam" (the term South Vietnam came into use in 1955), effectively elevating the country to
sovereign status. Collins' instructions were to support the leader Ngo Dinh Diem in subverting communism, by helping him to build an army and wage a military
campaign. In February 1955, Eisenhower dispatched the first American soldiers to Vietnam as military advisors to Diem's army. After Diem announced the formation
of the Republic of Vietnam (RVN, commonly known as South Vietnam) in October, Eisenhower immediately recognized the new state and offered military, economic,
and technical assistance.
</item 37>

<item 38>
Indonesia–Timor Leste Commission of Truth and Friendship
The Indonesia–Timor Leste Commission on Truth and Friendship was a truth commission established jointly by the governments of Indonesia and East Timor in August
2005. The commission was officially created to investigate acts of violence that occurred around the independence referendum held in East Timor in 1999 and
sought to find the "conclusive truth" behind the events. After holding private hearings and document reviews, the commission handed in the final report on July
15, 2008 to the presidents of both nations, and was fully endorsed by Indonesian President Susilo Bambang Yudhoyono, providing the first acknowledgement by the
government of Indonesia of the human rights violations committed by state institutions in Timor. The commission is notable for being the first modern truth
commission to be bilateral.
</item 38>

<item 39>
List of heads of state of South Africa
No State President (Birth -- Death) Portrait Tenure Elected Political affiliation (at time of appointment) Prime Minister Took office Left office Charles
Robberts Swart (1894 -- 1982) 31 May 1961 1 June 1967 (resigned.) -- National Party Verwoerd Vorster -- Eben Dönges (1898 -- 1968) Elected but did not take
office because of illness National Party -- Jozua François Naudé (1889 -- 1969) 1 June 1967 10 April 1968 -- National Party Vorster Jacobus Johannes Fouché
(1898 -- 1980) 10 April 1968 9 April 1975 -- National Party Vorster -- Johannes de Klerk (1903 -- 1979) 9 April 1975 19 April 1975 -- National Party Vorster
Nico Diederichs (1903 -- 1978) 19 April 1975 21 August 1978 (died in office.)
</item 39>

<item 40>
Karnataka State Human Rights Commission
The Karnataka State Human Rights Commission was formally constituted by the Government order No. LAW 20 LAG 05 dated 28 June 2005. However, the present
chairperson and members were appointed by the Governor of Karnataka vide notification No. LAW 17 HRC 2005 Dt. 23.07. 2007 & 28.07. 2007
</item 40>

<item 41>
David Dacko
David Dacko (; 24 March 1930 – 20 November 2003) was a Central African politician who served as the 1st President of the Central African Republic from 14 August
1960 to 1 January 1966, and 3rd President from 21 September 1979 to 1 September 1981. After his second removal from power in a "coup d'état" led by General
André Kolingba, he pursued an active career as an opposition politician and presidential candidate with many loyal supporters; Dacko was an important political
figure in the country for over 50 years.
</item 41>

<item 42>
Togo
Togo (), officially the Togolese Republic (), is a country in West Africa bordered by Ghana to the west, Benin to the east and Burkina Faso to the north. The
sovereign state extends south to the Gulf of Guinea, where its capital Lomé is located. Togo covers , making it one of the smallest countries in Africa, with a
population of approximately /1e6 round 1 million.
</item 42>

<item 43>
Prime Minister of Pakistan
This position places its holder in leadership of the nation and in control over all matters of internal and foreign policy. The last holder of this position was
Nawaz Sharif who was recently disqualified by the Supreme Court. He was replaced by interim Prime Minister Shahid Khaqan Abbasi. The Prime Minister is elected
by the members of the National Assembly and therefore is usually the leader of the majority party in the parliament. The Constitution of Pakistan vests the
executive powers in the Prime Minister, who is responsible for appointing the Cabinet as well as running the executive branch, taking and authorising executive
decisions, appointments and recommendations that require executive confirmation of the Prime Minister.
</item 43>

<item 44>
Frédéric Bintsamou
In April 2007, Bintsamou signed a peace agreement with the central government in Brazzaville. Under the agreement, Bintsamou was to disband his militia in
exchange for a position as a deputy minister responsible for peace and reparations.
</item 44>

<item 45>
Estanislau da Silva
After Timor Leste achieved independence in 2002, Da Silva was appointed as the country's first Minister for Agriculture, Forestry and Fisheries. On 10 July
2006, he was sworn in as the First Deputy Prime Minister of Timor Leste. He was sworn in as the acting Prime Minister on 19 May 2007 to replace José Ramos-Horta
who had been elected President of the young nation. He left office when Xanana Gusmão was sworn in as Prime Minister on 8 August 2007, following the June 2007
parliamentary election.
</item 45>

<item 46>
State of Goshen
Located in Tswana territory west of the Transvaal, Goshen existed as an independent nation for a short period; from 1882 to 1883 as the State of Goshen and,
after unification with neighbouring Stellaland, as the United States of Stellaland (Dutch: "Verenigde Staten van Stellaland") from 1883 to 1885.
</item 46>

<item 47>
Barthélemy Boganda
Barthélemy Boganda (4 April 1910 – 29 March 1959) was the leading nationalist politician of what is now the Central African Republic. Boganda was active prior
to his country's independence, during the period when the area, part of French Equatorial Africa, was administered by France under the name of Oubangui-Chari.
He served as the first Prime Minister of the Central African Republic autonomous territory.
</item 47>

<item 48>
Myanmar
For most of its independent years, the country has been engrossed in rampant ethnic strife and Burma's myriad ethnic groups have been involved in one of the
world's longest-running ongoing civil wars. During this time, the United Nations and several other organisations have reported consistent and systematic human
rights violations in the country. In 2011, the military junta was officially dissolved following a 2010 general election, and a nominally civilian government
was installed. While former military leaders still wield enormous power in the country, Burmese Military have taken steps toward relinquishing control of the
government. This, along with the release of Aung San Suu Kyi and political prisoners, has improved the country's human rights record and foreign relations, and
has led to the easing of trade and other economic sanctions. There is, however, continuing criticism of the government's treatment of the Muslim Rohingya
minority and its poor response to the religious clashes. In the landmark 2015 election, Aung San Suu Kyi's party won a majority in both houses, ending military
rule.
</item 48>

<item 49>
Embassy of the Philippines, Bandar Seri Begawan
The Embassy of the Philippines in Bandar Seri Begawan is the diplomatic mission of the Republic of the Philippines to the Sultanate of Brunei. Opened in 1984
after Brunei gained independence from the United Kingdom, it is currently located in the Diplomatic Enclave of Bandar Seri Begawan, behind the offices of the
country's Ministry of Culture, Youth and Sports.
</item 49>

<item 50>
Indian National Congress
From 2004 to 2014, the Congress - led United Progressive Alliance, a coalition of several regional parties, formed the Indian government, and was headed by
Prime Minister Manmohan Singh. The leader of the party during the period, Sonia Gandhi has served the longest term as the president of the party. As of March
2018, the party is in power in three states: Punjab, Karnataka and Mizoram and the union territory of Puducherry.
</item 50>

<item 51>
Nanjing
The Xinhai Revolution led to the founding of the Republic of China in January 1912 with Sun Yat-sen as the first provisional president and Nanking was selected
as its new capital. However, the Qing Empire controlled large regions to the north, so revolutionaries asked Yuan Shikai to replace Sun as president in exchange
for the abdication of Puyi, the Last Emperor. Yuan demanded the capital be Beijing (closer to his power base).
</item 51>

<item 52>
Cabinet of Franjo Gregurić
The Third Government of the Republic of Croatia () or The Government of National Unity (Croatian: "Vlada nacionalnog jedinstva") was the Croatian Government
cabinet led by Prime Minister Franjo Gregurić. It was announced on 17 July 1991 in response to the escalation of the Croatian War of Independence. It was the
3rd cabinet of Croatia since the first multi-party elections, and its term ended on 12 August 1992 after the first parliamentary election under the 1990
Croatian Constitution. During the term of this cabinet Croatia gained internationally diplomatic recognition and became a member of the United Nations.
</item 52>

<item 53>
Sheikh Mukhtar Mohamed Hussein
Sheikh Mukhtar Mohamed Hussein (, ‎; 1912 – June 12, 2012) was the speaker of the Somali parliament, and briefly an interim President of Somalia in 1969.
</item 53>

<item 54>
United Nations General Assembly resolution ES-10/L.22
On 6 December 2017, US President Donald Trump said that he would recognise Jerusalem as Israel's capital and begin the process of moving the embassy from Tel
Aviv to Jerusalem. This was a departure from previous Security Council resolutions and prevailing international norms (where no state either recognises
Jerusalem as a national capital nor has an embassy there).
</item 54>

<item 55>
Somalis
A referendum was held in neighboring Djibouti (then known as French Somaliland) in 1958, on the eve of Somalia's independence in 1960, to decide whether or not
to join the Somali Republic or to remain with France. The referendum turned out in favour of a continued association with France, largely due to a combined yes
vote by the sizable Afar ethnic group and resident Europeans. There was also widespread vote rigging, with the French expelling thousands of Somalis before the
referendum reached the polls. The majority of those who voted no were Somalis who were strongly in favour of joining a united Somalia, as had been proposed by
Mahmoud Harbi, Vice President of the Government Council. Harbi was killed in a plane crash two years later. Djibouti finally gained its independence from France
in 1977, and Hassan Gouled Aptidon, a Somali who had campaigned for a yes vote in the referendum of 1958, eventually wound up as Djibouti's first president
(1977–1991).
</item 55>

<item 56>
Fidelia Njeze
Fidelia Akuabata Njeze (born 8 June 1964) is the current Nigerian Ambassador to Switzerland and Liechtenstein. Njeze was previously appointed Nigerian minister
of Aviation on 6 April 2010, when Acting President Goodluck Jonathan announced his new cabinet. Before that appointment, she served as Minister of State for
Agriculture and Water Resources and also Minister of State for Defence in the cabinet of late President Umaru Yar'Adua.
</item 56>

<item 57>
Dissolution of the Soviet Union
On December 7, 1989, the Communist Party of Lithuania under the leadership of Algirdas Brazauskas, split from the Communist Party of the Soviet Union and
abandoned its claim to have a constitutional ``leading role ''in politics. A smaller loyalist faction of the Communist Party, headed by hardliner Mykolas
Burokevičius, was established and remained affiliated with the CPSU. However, Lithuania's governing Communist Party was formally independent from Moscow's
control -- a first for Soviet Republics and a political earthquake that prompted Gorbachev to arrange a visit to Lithuania the following month in a futile
attempt to bring the local party back under control. The following year, the Communist Party lost power altogether in multiparty parliamentary elections which
had caused Vytautas Landsbergis to become the first non-Communist president of Lithuania since its forced incorporation into the USSR.
</item 57>

<item 58>
Guinea-Bissau
An armed rebellion beginning in 1956 by the African Party for the Independence of Guinea and Cape Verde (PAIGC) under the leadership of Amílcar Cabral gradually
consolidated its hold on then Portuguese Guinea. Unlike guerrilla movements in other Portuguese colonies, the PAIGC rapidly extended its military control over
large portions of the territory, aided by the jungle-like terrain, its easily reached borderlines with neighbouring allies, and large quantities of arms from
Cuba, China, the Soviet Union, and left-leaning African countries. Cuba also agreed to supply artillery experts, doctors, and technicians. The PAIGC even
managed to acquire a significant anti-aircraft capability in order to defend itself against aerial attack. By 1973, the PAIGC was in control of many parts of
Guinea, although the movement suffered a setback in January 1973 when Cabral was assassinated.
</item 58>

<item 59>
Mayor of Jersey City, New Jersey
The Mayor of the City of Jersey City is the head of the executive branch of government of Jersey City, New Jersey, United States. The mayor has the duty to
enforce the municipal charter and ordinances; prepare the annual budget; appoint deputy mayors, department heads, and aides; and approve or veto ordinances
passed by the City Council. The mayor is popularly elected in a nonpartisan general election. The office is held for a four - year term without term limits,
although the current term is a four - and - a-half - year term, due to a change in election dates.
</item 59>

<item 60>
Republic of the Congo
The Republic of the Congo ( , ), also known as Congo-Brazzaville, the Congo Republic, West Congo, ROC or simply the Congo, is a country located in the western
coast of Central Africa. It is bordered by five countries: Gabon to its west; Cameroon to its northwest and the Central African Republic to its northeast; the
Democratic Republic of the Congo to the southeast and the Angolan exclave of Cabinda to its south; and the Atlantic Ocean to its southwest.
</item 60>

<item 61>
Fort Vredeburg Museum
Fort Vredeburg Museum (Official Indonesian name, Museum Benteng Vredeburg Yogyakarta), was a former colonial fortress located in the city of Yogyakarta. The
military complex has been converted into an Independence Struggle Museum which was opened in 1992. It is located in front of Gedung Agung and Kraton Yogyakarta
(Sultan's Palace).
</item 61>

<item 62>
Prime Minister of Pakistan
Prime Minister of the Islamic Republic of Pakistan وزیر اعظم Standard of the Prime Minister of Pakistan Incumbent Nasirul Mulk (caretaker) since 1 June 2018
Style His Excellency (diplomatic) Mr. Prime Minister (informal) Honourable Prime Minister (formal) Member of Cabinet Common Interests Council National Assembly
Reports to President Residence Prime Minister House Seat Islamabad Appointer ECP: by a Convention that is held in the National Assembly, based on appointee's
ability to command confidence among the majority of the members. Term length 5 years. Inaugural holder Liaquat Ali Khan (1947 -- 1951) Formation 14 August 1947;
70 years ago (1947 - 08 - 14) Website www.pmo.gov.pk/
</item 62>

<item 63>
Benghazi al-Jadida
Benghazi al-Jadida or New benghazi is a Basic People's Congress administrative division of Benghazi, Libya. It is part of the city of Benghazi located east of
the port and west of Al-Hawari.
</item 63>

<item 64>
British Togoland
Following the Second World War, the political status of British Togoland changed – it became a United Nations Trust Territory, although still administered by
the United Kingdom. During the decolonization of Africa, a plebiscite was organised in British Togoland in May 1956 to decide the future of the territory. A
majority of voters taking part voted to merge the territory with the neighbouring Gold Coast, a British Crown colony.
</item 64>

<item 65>
Justice Party (United States)
The Justice Party USA is a political party in the United States. It was organized in November 2011 by a group of political activists including former mayor of
Salt Lake City Rocky Anderson as an alternative to what he saw as a duopoly of the two major political parties. One of the major goals of the Justice Party is
removing corporate influence and other concentrated wealth from politics.
</item 65>

<item 66>
Guam
Guam (i/ˈɡwɑːm/ or /ˈɡwɒm/; Chamorro: Guåhån;[needs IPA] formally the Territory of Guam) is an unincorporated and organized territory of the United States.
Located in the northwestern Pacific Ocean, Guam is one of five American territories with an established civilian government. The capital city is Hagåtña, and
the most populous city is Dededo. In 2015, 161,785 people resided on Guam. Guamanians are American citizens by birth. Guam has an area of 544 km2 (210 sq mi)
and a density of 297/km² (770/sq mi). It is the largest and southernmost of the Mariana Islands, and the largest island in Micronesia. Among its municipalities,
Mongmong-Toto-Maite has the highest density at 1,425/km² (3,691/sq mi), whereas Inarajan and Umatac have the lowest density at 47/km² (119/sq mi). The highest
point is Mount Lamlam at 406 meters (1,332 ft) above sea level.
</item 66>

<item 67>
Myanmar
The impact of the post-election reforms has been observed in numerous areas, including ASEAN's approval of Myanmar's bid for the position of ASEAN chair in
2014; the visit by United States Secretary of State Hillary Clinton in December 2011 for the encouragement of further progress, which was the first visit by a
Secretary of State in more than fifty years, during which Clinton met with the Burmese president and former military commander Thein Sein, as well as opposition
leader Aung San Suu Kyi; and the participation of Aung San Suu Kyi's National League for Democracy (NLD) party in the 2012 by-elections, facilitated by the
government's abolition of the laws that previously barred the NLD. As of July 2013, about 100 political prisoners remain imprisoned, while conflict between the
Burmese Army and local insurgent groups continues.
</item 67>

<item 68>
President of Sierra Leone
As the head of the executive branch of the Sierra Leone government, the president implements laws passed by parliament. The president has influence, especially
over members of the party of the President in the legislative branch of Parliament. The president constitutionally appoints judges of the Sierra Leone Judicial
branch, including judges of the high court, the court of appeals and the Supreme Court. The president heads a Cabinet of ministers, which must be approved by
the Parliament. The president is the most famous, the most powerful, and the most influential person in the Government of Sierra Leone. The President of Sierra
Leone is addressed as His Excellency. The current President of Sierra Leone is Rt. Brigadier Julius Maada Bio.
</item 68>

<item 69>
Marshall Islands
Legislative power lies with the Nitijela. The upper house of Parliament, called the Council of Iroij, is an advisory body comprising twelve tribal chiefs. The
executive branch consists of the President and the Presidential Cabinet, which consists of ten ministers appointed by the President with the approval of the
Nitijela. The twenty-four electoral districts into which the country is divided correspond to the inhabited islands and atolls. There are currently four
political parties in the Marshall Islands: Aelon̄ Kein Ad (AKA), United People's Party (UPP), Kien Eo Am (KEA) and United Democratic Party (UDP). Rule is shared
by the AKA and the UDP. The following senators are in the legislative body:
</item 69>

<item 70>
East Timor
34 ° S 125.34 ° E ﻿ / - 8.34; 125.34 Official languages Tetum Portuguese National languages 15 languages (show) Atauru Baikeno Bekais Bunak Fataluku Galoli
Habun Idalaka Kawaimina Kemak Makalero Makasae Makuva Mambai Tokodede Religion (2010) 96.9% Roman Catholic 3.1% other religions Demonym East Timorese Timorese
Maubere (informal) Government Unitary semi-presidential constitutional republic President Francisco Guterres Prime Minister Mari Alkatiri Legislature National
Parliament Formation Portuguese Timor 16th century Independence declared 28 November 1975 Annexation by Indonesia 17 July 1976 Administered by UNTAET 25 October
1999 Independence restored 20 May 2002 Area Total 15,410 km (5,950 sq mi) (154th) Water (%) negligible Population 2015 census 1,167,242 Density 78 / km (202.0 /
sq mi) GDP (PPP) 2017 estimate Total $4.567 billion Per capita $5,
</item 70>

<item 71>
Muammar Gaddafi
Rising numbers of reformist technocrats attained positions in the country's governance; best known was Gaddafi's son and heir apparent Saif al-Islam Gaddafi,
who was openly critical of Libya's human rights record. He led a group who proposed the drafting of the new constitution, although it was never adopted, and in
October 2009 was appointed to head the PSLC. Involved in encouraging tourism, Saif founded several privately run media channels in 2008, but after criticising
the government they were nationalised in 2009. In October 2010, Gaddafi apologized to African leaders on behalf of Arab nations for their involvement in the
African slave trade.
</item 71>

<item 72>
Jakarta
Jakarta (/ dʒ əˈkɑːrtə /, Indonesian pronunciation: (dʒaˈkarta)), officially the Special Capital Region of Jakarta, is the capital of Indonesia, which was
formerly known as Batavia during Dutch East Indies and Sunda Kelapa during Sunda Kingdom. Located on the northwest coast of the world's most populous island of
Java, Jakarta is the center of economics, culture and politics of Indonesia, with a population of 10,075,310 as of 2014. Greater Jakarta metropolitan area,
which is known as Jabodetabek (a name formed by combining the initial syllables of Jakarta, Bogor, Depok, Tangerang and Bekasi), is the second largest urban
agglomeration and 2nd largest city area in the world after Tokyo, with a population of 30,214,303 inhabitants as of 2010 census. Jakarta's business
opportunities, as well as its potential to offer a higher standard of living, attract migrants from all over the Indonesian archipelago, making it a melting pot
of many communities and cultures.
</item 72>

<item 73>
List of Ramon Magsaysay Award winners
Year Recipient Nationality or Base Country Pandurang Shastri Athavale India 2001 Oung Chanthol Cambodia 2001 Dita Indah Sari Indonesia 2002 Sandeep Pandey India
2003 Aniceto Guterres Lopes Timor - Leste Benjamin Abadiano Philippines 2005 Hye - Ran Yoon South Korea 2006 Arvind Kejriwal India 2007 Chen Guangcheng China
2007 Chung To United States in Hong Kong 2008 Ananda Galappatti Sri Lanka 2009 Ka Hsaw Wa Burma 2011 Nileema Mishra India 2012 Ambrosius Ruwindrijarto Indonesia
2014 Randy Halasan Philippines 2015 Sanjiv Chaturvedi India 2016 Thodur Madabusi Krishna India
</item 73>

<item 74>
Brunei
Brunei ( ), officially the Nation of Brunei, the Abode of Peace (, Jawi: ), is a country located on the north coast of the island of Borneo in Southeast Asia.
Apart from its coastline with the South China Sea, the country is completely surrounded by the Malaysian state of Sarawak. It is separated into two parts by the
Sarawak district of Limbang. Brunei is the only sovereign state completely on the island of Borneo; the remainder of the island's territory is divided between
the nations of Malaysia and Indonesia. Brunei's population was in .
</item 74>

<item 75>
Speaker of the New Zealand House of Representatives
In New Zealand, the Speaker of the House of Representatives (Māori: Te Mana Whakawā o te Whare) is the individual who chairs the country's legislative body, the
New Zealand House of Representatives. The individual who holds the position is elected by members of the House from among their number in the first session
after each general election. The current Speaker is Trevor Mallard, who was initially elected on 7 November 2017.
</item 75>

<item 76>
Republic of the Congo
The Republic of the Congo (French: République du Congo), also known as the Congo - Brazzaville, the Congo Republic, West Congo, the former French Congo, or
simply the Congo, is a country in Central Africa. It is bordered by five countries: Gabon and the Atlantic Ocean to the west; Cameroon to the northwest; the
Central African Republic to the northeast; the Democratic Republic of the Congo to the east and south; and the Angolan exclave of Cabinda to the southwest.
</item 76>

<item 77>
Jibrell Ali Salad
President Jibrell Ali Salaad was born 1939 in Laasqoray in Sanaag region of Somalia. His full name is Jibrell Ali Salaad Aadan Garaad Awl. He is a member of the
Warsangeli Royal family, one of the oldest royal dynasties in Somalia which dates back to the 13th century.
</item 77>

<item 78>
Samoa
After repeated efforts by the Samoan independence movement, the New Zealand Western Samoa Act 1961 of 24 November 1961 granted Samoa independence effective 1
January 1962, upon which the Trusteeship Agreement terminated. Samoa also signed a friendship treaty with New Zealand. Samoa, the first small-island country in
the Pacific to become independent, joined the Commonwealth of Nations on 28 August 1970. While independence was achieved at the beginning of January, Samoa
annually celebrates 1 June as its independence day.
</item 78>

<item 79>
President of the European Parliament
President of the European Parliament Logo of the Parliament Flag of the EU Incumbent Antonio Tajani since 17 January 2017 European Parliament Institutions of
the European Union Style Mr. President (When addressed in the Parliament) Status Presiding officer Member of European Parliament Residence Louise Weiss building
Seat Strasbourg, France Appointer European Parliament Term length Two years and six months, renewable once Inaugural holder Paul Henri Spaak / Robert Schuman
Formation 1952 / 1958 Deputy Vice President of the European Parliament Website europarl.europa.eu
</item 79>

<item 80>
Guinea-Bissau
Portuguese natives comprise a very small percentage of Guinea-Bissauans. After Guinea-Bissau gained independence, most of the Portuguese nationals left the
country. The country has a tiny Chinese population. These include traders and merchants of mixed Portuguese and Chinese ancestry from Macau, a former Asian
Portuguese colony.
</item 80>

<item 81>
Central African Republic
In the Ubangi-Shari Territorial Assembly election in 1957, MESAN captured 347,000 out of the total 356,000 votes, and won every legislative seat, which led to
Boganda being elected president of the Grand Council of French Equatorial Africa and vice-president of the Ubangi-Shari Government Council. Within a year, he
declared the establishment of the Central African Republic and served as the country's first prime minister. MESAN continued to exist, but its role was limited.
After Boganda's death in a plane crash on 29 March 1959, his cousin, David Dacko, took control of MESAN and became the country's first president after the CAR
had formally received independence from France. Dacko threw out his political rivals, including former Prime Minister and Mouvement d'évolution démocratique de
l'Afrique centrale (MEDAC), leader Abel Goumba, whom he forced into exile in France. With all opposition parties suppressed by November 1962, Dacko declared
MESAN as the official party of the state.
</item 81>

<item 82>
Leader of Opposition (Uganda)
The Leader of Opposition (LOP) in Uganda is the title bestowed upon the elected leader of the largest political party not within the ruling government. The
Leader of Opposition appoints and heads an alternative Shadow Cabinet whose duty is to challenge and influence government legislation on the floor of Parliament
The current Leader of Opposition and first Ugandan female to hold the position is Hon. Winnie Kiiza of the Forum for Democratic Change. The Opposition in Uganda
is made up of members from Forum for Democratic Change, Democratic Party, Uganda People's Congress, Congress Party and JEEMA.
</item 82>

<item 83>
Republic of the Congo
The capital, Brazzaville, is located on the Congo River, in the south of the country, immediately across from Kinshasa, the capital of the Democratic Republic
of the Congo.
</item 83>

<item 84>
Djibouti
Djibouti ( (listen) jih-BOO-tee; Afar: Yibuuti, Arabic: جيبوتي‎ Jībūtī, French: Djibouti, Somali: Jabuuti, officially the Republic of Djibouti) is a country
located in the Horn of Africa. It is bordered by Eritrea in the north, Ethiopia in the west and south, and Somalia in the southeast. The remainder of the border
is formed by the Red Sea and the Gulf of Aden at the east. Djibouti occupies a total area of 23,200 km2 (8,958 sq mi). The state of Djibouti is predominantly
inhabited by two ethnic groups, the Somali and the Afar people, the Somalis being the major ethnic group of the country.
</item 84>

<item 85>
Prime Minister of New Zealand
The Prime Minister of New Zealand (Māori: Te Pirimia o Aotearoa) is the head of government of New Zealand. The incumbent Prime Minister, Jacinda Ardern, leader
of the New Zealand Labour Party, took office on 26 October 2017.
</item 85>

<item 86>
Jakarta
Jakarta is officially a province with special capital region status, yet is commonly referred to as a city. The Jakarta provincial government administers five
administrative cities and one administrative regency.
</item 86>

<item 87>
Denny Januar Ali
Denny Januar Ali, known as Denny JA (born 4 January 1963 in Palembang, South Sumatra) is an intellectual entrepreneur and best-selling author. He holds records
in the academic, political, social media, literature and cultural worlds in Indonesia.
</item 87>

<item 88>
Burundi
Burundi (, ), officially the Republic of Burundi (, ; , or ), is a landlocked country amid the African Great Lakes region where East and Central Africa
converge. It is bordered by Rwanda to the north, Tanzania to the east and southeast, and the Democratic Republic of the Congo to the west; Lake Tanganyika lies
along its southwestern border. The capital is Gitega, having moved from Bujumbura in February 2019.
</item 88>

<item 89>
Governor-General of the Philippines
Governor - General of the Philippines Residence Fort San Pedro (1565 -- 1572) Palacio del Gobernador (1572 -- 1863) Malacañang Palace (1863 -- 1945) Mansion
House (1942 -- 1945) Appointer Viceroy of New Spain Monarch of Spain Monarch of Great Britain President of the United States Emperor of Japan Precursor Various,
the barangay system Formation 27 April 1565 First holder Miguel López de Legazpi (under Spain) Dawsonne Drake (under Great Britain) Wesley Merritt (under the
United States) Masaharu Homma (under Japan) Final holder Diego de los Ríos (under Spain) Dawsonne Drake (under Great Britain) Frank Murphy (under the United
States) Tomoyuki Yamashita (under Japan) Abolished 6 October 1945 Succession President of the Philippines
</item 89>

<item 90>
Governor-General of India
Upon independence in August 1947, the title of Viceroy was abolished. The representative of the British Sovereign became known once again as the Governor -
General. C. Rajagopalachari became the only Indian Governor - General. However, once India acquired independence, the Governor - General's role became almost
entirely ceremonial, with power being exercised on a day - to - day basis by the Indian cabinet. After the nation became a republic in 1950, the President of
India continued to perform the same functions.
</item 90>

<item 91>
Prime Minister of Jamaica
The Prime Minister of Jamaica is Jamaica's head of government, currently Andrew Holness. Holness, as leader of the governing Jamaica Labour Party (JLP), was
sworn in as Prime Minister on 3 March 2016, succeeding People's National Party (PNP) leader Portia Simpson - Miller. This was a result of the JLP's victory in
Jamaica's 25 February 2016 general election.
</item 91>

<item 92>
Sino-Tibetan relations during the Ming dynasty
According to Chen, the Ming officer of Hezhou (modern day Linxia) informed the Hongwu Emperor that the general situation in Dbus and Gtsang "was under control,"
and so he suggested to the emperor that he offer the second Phagmodru ruler, Jamyang Shakya Gyaltsen, an official title. According to the Records of the
Founding Emperor, the Hongwu Emperor issued an edict granting the title "Initiation State Master" to Sagya Gyaincain, while the latter sent envoys to the Ming
court to hand over his jade seal of authority along with tribute of colored silk and satin, statues of the Buddha, Buddhist scriptures, and sarira.
</item 92>

<item 93>
Territory of Papua
In 1949, the Territory and the Territory of New Guinea were established in an administrative union by the name of the Territory of Papua and New Guinea. That
administrative union was renamed as Papua New Guinea in 1971. Notwithstanding that it was part of an administrative union, the Territory of Papua at all times
retained a distinct legal status and identity; it was a Possession of the Crown whereas the Territory of New Guinea was initially a League of Nations mandate
territory and subsequently a United Nations trust territory. This important legal and political distinction remained until the advent of the Independent State
of Papua New Guinea in 1975.
</item 93>

<item 94>
1989 Tiananmen Square protests
Party and government leaders Name Position (s) in 1989 Deng Xiaoping Chairman of the Central Military Commission; de facto ``paramount leader ''Chen Yun
Chairman of the CPC Central Advisory Commission Zhao Ziyang General Secretary of the Communist Party of China First Vice-Chairman of the Central Military
Commission Li Peng Premier of the People's Republic of China Qiao Shi Secretary of the CPC Central Commission for Discipline Inspection Secretary of the CPC
Political and Legislative Affairs Committee Hu Qili First Secretary of the Secretariat of the Communist Party Yao Yilin First Vice Premier of the People's
Republic of China Yang Shangkun President of the People's Republic of China Vice-Chairman of the Central Military Commission Li Xiannian Chairman of the
Conference National Committee Wan Li Chairman of the Congress Standing Committee Wang Zhen Vice President of the People's Republic of China Jiang Zemin
Communist Party Shanghai Municipal Secretary Li Ximing Communist Party Beijing Municipal Secretary Zhu Rongji Mayor of Shanghai Chen Xitong Mayor of Beijing Hu
Jintao Communist Party Tibet Regional Secretary Wen Jiabao Chief of the General Office of the Communist Party of China Bold text indicates membership in the
Politburo Standing Committee Italics text indicates Great Eminent Officials
</item 94>

<item 95>
Sony Music
RCA/Jive Label Group CEO Barry Weiss left the company in March 2011 to become the new CEO of Island Def Jam and Universal Republic, which were both part of
Universal Music Group. Weiss had been the RCA/Jive Label Group CEO since 2008 and was head of Jive Records since 1991.
</item 95>

<item 96>
Leaders of the Vietnam War
He left his country on a French steamer in 1911 and traveled extensively around the world participating actively in the Communist International before returning
to Vietnam in 1941. He then organized and led the Viet Minh to fight for Vietnamese Independence. He became more popular for his declaration of Vietnam
independence from France, which paraphrased a part of the U.S declaration of independence that says ``All men are created equal... ''Since 1945, he became a
prime minister and president of the Democratic Republic of Vietnam (North Vietnam). In the late 1950s, Ho Chi Minh organized another communist guerrilla
movement widely known as Viet Cong in South Vietnam.
</item 96>

<item 97>
Nigeria
The new head of state, Ibrahim Babangida, declared himself president and commander in chief of the armed forces and the ruling Supreme Military Council. He set
1990 as the official deadline for a return to democratic governance. Babangida's tenure was marked by a flurry of political activity: he instituted the
International Monetary Fund's Structural Adjustment Program (SAP) to aid in the repayment of the country's crushing international debt, which most federal
revenue was dedicated to servicing. He enrolled Nigeria in the Organisation of the Islamic Conference, which aggravated religious tensions in the country.
</item 97>

<item 98>
Father of the Nation
In postcolonial Africa, "father of the nation" was a title used by many leaders both to refer to their role in the independence movement as a source of
legitimacy, and to use paternalist symbolism as a source of continued popularity. On Joseph Stalin's seventieth birthday in 1949, he was bestowed with the title
"Father of Nations" for his establishment of "people's democracies" in countries occupied by the USSR after World War II.The title "Father of the Nation" is
sometimes politically contested. The 1972 Constitution of Bangladesh declared Sheikh Mujibur Rahman to be "father of the nation". The BNP government removed
this in 2004, to the protests of the oppostition Awami League, led by Rahman's daughter Sheikh Hasina. A motion in the Parliament of Slovakia to proclaim
controversial pre-war leader Andrej Hlinka "father of the nation" barely failed in September 2007.
</item 98>

<item 99>
Warren Hastings
Warren Hastings (6 December 1732 – 22 August 1818), an English statesman, was the first Governor of the Presidency of Fort William (Bengal), the head of the
Supreme Council of Bengal, and thereby the first "de facto" Governor-General of India from 1774 to 1785. In 1787, he was accused of corruption and impeached,
but after a long trial, he was acquitted in 1795. He was made a Privy Counsellor in 1814.
</item 99>

<item 100>
Samoa
Fiame Mata'afa Faumuina Mulinu’u II, one of the four highest-ranking paramount chiefs in the country, became Samoa's first Prime Minister. Two other paramount
chiefs at the time of independence were appointed joint heads of state for life. Tupua Tamasese Mea'ole died in 1963, leaving Malietoa Tanumafili II sole head
of state until his death on 11 May 2007, upon which Samoa changed from a constitutional monarchy to a parliamentary republic de facto. The next Head of State,
Tuiatua Tupua Tamasese Efi, was elected by the legislature on 17 June 2007 for a fixed five-year term, and was re-elected unopposed in July 2012.
</item 100>
=== END ITEM id=ca1a142870456481 ===
