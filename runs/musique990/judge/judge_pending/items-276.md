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

=== ITEM id=5c7c5b44ec757f68 ===
Gold sentences and facts:
Sentence 0: Kiwil began his career as a stand-up comedian and film actor in Indonesia. He has since appeared in the films "Tulalit", "Paku Kuntilanak", "Setan Budeg", and "Nenek Gayung". Kiwil also become one of the cast of the Indonesian comedy show "Yuk Keep Smile".
  Fact 0.0: Kiwil began his career as a stand-up comedian in Indonesia.
  Fact 0.1: Kiwil began his career as a film actor in Indonesia.
  Fact 0.2: Kiwil has since appeared in the film 'Tulalit'.
  Fact 0.3: Kiwil has since appeared in the film 'Paku Kuntilanak'.
  Fact 0.4: Kiwil has since appeared in the film 'Setan Budeg'.
  Fact 0.5: Kiwil has since appeared in the film 'Nenek Gayung'.
  Fact 0.6: Kiwil became one of the cast of the Indonesian comedy show 'Yuk Keep Smile'.
Sentence 1: The Indonesia–Timor Leste Commission on Truth and Friendship was a truth commission established jointly by the governments of Indonesia and East Timor in August 2005. The commission was officially created to investigate acts of violence that occurred around the independence referendum held in East Timor in 1999 and sought to find the "conclusive truth" behind the events. After holding private hearings and document reviews, the commission handed in the final report on July 15, 2008 to the presidents of both nations, and was fully endorsed by Indonesian President Susilo Bambang Yudhoyono, providing the first acknowledgement by the government of Indonesia of the human rights violations committed by state institutions in Timor. The commission is notable for being the first modern truth commission to be bilateral.
  Fact 1.0: The Indonesia–Timor Leste Commission on Truth and Friendship was a truth commission.
  Fact 1.1: The Indonesia–Timor Leste Commission on Truth and Friendship was established jointly by the governments of Indonesia and East Timor in August 2005.
  Fact 1.2: The commission was officially created to investigate acts of violence that occurred around the independence referendum held in East Timor in 1999.
  Fact 1.3: The commission sought to find the 'conclusive truth' behind the events.
  Fact 1.4: After holding private hearings and document reviews, the commission handed in its final report on July 15, 2008.
  Fact 1.5: The commission handed its final report to the presidents of both nations.
  Fact 1.6: The final report was fully endorsed by Indonesian President Susilo Bambang Yudhoyono.
  Fact 1.7: The final report provided the first acknowledgement by the government of Indonesia of the human rights violations committed by state institutions in Timor.
  Fact 1.8: The commission is notable for being the first modern truth commission to be bilateral.
Sentence 2: Democratic Republic of Timor - Leste Repúblika Demokrátika Timór Lorosa'e (Tetum) República Democrática de Timor - Leste (Portuguese) Flag Coat of arms Motto: Unidade, Acção, Progresso (Portuguese) Unidade, Asaun, Progresu (Tetum) (English: ``Unity, Action, Progress '') Anthem: Pátria (Portuguese) (English:`` Fatherland'') Capital and largest city Dili 8 ° 20 ′ S 125 ° 20 ′ E ﻿ / ﻿ 8.34 ° S 125.34 ° E ﻿ / - 8.34; 125.34 Coordinates: 8 ° 20 ′ S 125 ° 20 ′ E ﻿ / ﻿ 8.34 ° S 125.34 ° E ﻿ / - 8.34; 125.34 Official languages Tetum Portuguese National languages 15 languages (show) Atauru Baikeno Bekais Bunak Fataluku Galoli Habun Idalaka Kawaimina Kemak Makalero Makasae Makuva Mambai Tokodede Religion (2010) 96.9% Roman Catholic 3.1% other religions Demonym East Timorese Timorese Maubere (informal) Government Unitary semi-presidential constitutional republic President Francisco Guterres Prime Minister Mari Alkatiri Legislature National Parliament Formation Portuguese Timor 16th century Independence declared 28 November 1975 Annexation by Indonesia 17 July 1976 Administered by UNTAET 25 October 1999 Independence restored 20 May 2002 Area Total 15,410 km (5,950 sq mi) (154th) Water (%) negligible Population 2015 census 1,167,242 Density 78 / km (202.0 / sq mi) GDP (PPP) 2017 estimate Total $4.567 billion Per capita $5,479 (148th) GDP (nominal) 2014 estimate Total $2.498 billion Per capita $3,330 HDI (2015) 0.605 medium 133rd Currency United States Dollar (USD) Time zone (UTC + 9) Drives on the left Calling code + 670 ISO 3166 code TL Internet TLD. tl Website timor-leste.gov.tl Fifteen further ``national languages ''are recognised by the Constitution. Centavo coins also used.. tp has been phased out.
  Fact 2.0: The Democratic Republic of Timor-Leste's Tetum name is Repúblika Demokrátika Timór Lorosa'e.
  Fact 2.1: The Democratic Republic of Timor-Leste's Portuguese name is República Democrática de Timor - Leste.
  Fact 2.2: The motto of Timor-Leste is 'Unidade, Acção, Progresso' in Portuguese and 'Unidade, Asaun, Progresu' in Tetum, meaning 'Unity, Action, Progress'.
  Fact 2.3: The anthem of Timor-Leste is 'Pátria', meaning 'Fatherland' in English.
  Fact 2.4: The capital and largest city of Timor-Leste is Dili.
  Fact 2.5: Dili is located at 8°20′S 125°20′E.
  Fact 2.6: The official languages of Timor-Leste are Tetum and Portuguese.
  Fact 2.7: Timor-Leste has 15 national languages: Atauru, Baikeno, Bekais, Bunak, Fataluku, Galoli, Habun, Idalaka, Kawaimina, Kemak, Makalero, Makasae, Makuva, Mambai and Tokodede.
  Fact 2.8: In 2010, 96.9% of the religion in Timor-Leste was Roman Catholic.
  Fact 2.9: In 2010, 3.1% of the religion in Timor-Leste was other religions.
  Fact 2.10: The demonyms of Timor-Leste are East Timorese and Timorese; the informal demonym is Maubere.
  Fact 2.11: Timor-Leste is a unitary semi-presidential constitutional republic.
  Fact 2.12: Francisco Guterres is President of Timor-Leste.
  Fact 2.13: Mari Alkatiri is Prime Minister of Timor-Leste.
  Fact 2.14: The legislature of Timor-Leste is the National Parliament.
  Fact 2.15: Timor-Leste's formation began with Portuguese Timor in the 16th century.
  Fact 2.16: Timor-Leste declared independence on 28 November 1975.
  Fact 2.17: Indonesia annexed Timor-Leste on 17 July 1976.
  Fact 2.18: Timor-Leste was administered by UNTAET from 25 October 1999.
  Fact 2.19: Timor-Leste's independence was restored on 20 May 2002.
  Fact 2.20: The total area of Timor-Leste is 15,410 km² (5,950 sq mi), ranking 154th; water area is negligible.
  Fact 2.21: The 2015 census population of Timor-Leste was 1,167,242.
  Fact 2.22: The population density of Timor-Leste was 78 per km² (202.0 per sq mi).
  Fact 2.23: The 2017 estimated GDP (PPP) of Timor-Leste was a total of $4.567 billion.
  Fact 2.24: The 2017 estimated GDP (PPP) per capita of Timor-Leste was $5,479, ranking 148th.
  Fact 2.25: The 2014 estimated nominal GDP of Timor-Leste was a total of $2.498 billion.
  Fact 2.26: The 2014 estimated nominal GDP per capita of Timor-Leste was $3,330.
  Fact 2.27: The HDI of Timor-Leste in 2015 was 0.605, medium, ranking 133rd.
  Fact 2.28: The currency of Timor-Leste is the United States Dollar (USD).
  Fact 2.29: The time zone of Timor-Leste is UTC+9.
  Fact 2.30: Timor-Leste drives on the left.
  Fact 2.31: The calling code of Timor-Leste is +670.
  Fact 2.32: The ISO 3166 code of Timor-Leste is TL.
  Fact 2.33: The internet top-level domain of Timor-Leste is .tl.
  Fact 2.34: The website of Timor-Leste is timor-leste.gov.tl.
  Fact 2.35: Fifteen further national languages are recognised by the Constitution of Timor-Leste.
  Fact 2.36: Centavo coins are also used in Timor-Leste.
  Fact 2.37: The .tp domain of Timor-Leste has been phased out.

Retrieved items:
<item 1>
Namibia
The Namibian Constitution adopted in February 1990 incorporated protection for human rights, compensation for state expropriations of private property, an
independent judiciary and an executive presidency (the constituent assembly became the national assembly). The country officially became independent on 21 March
1990. Sam Nujoma was sworn in as the first President of Namibia watched by Nelson Mandela (who had been released from prison the previous month) and
representatives from 147 countries, including 20 heads of state. Walvis Bay was ceded to Namibia in 1994 upon the end of Apartheid in South Africa.[citation
needed]
</item 1>

<item 2>
Panama Canal Zone
Roosevelt was angered by the Colombians' actions, especially when the Colombian Senate made a counteroffer that was more financially advantageous to Colombia. A
Frenchman who had worked on his nation's canal efforts, Philippe Bunau - Varilla, represented Panamanian insurgents; he met with Roosevelt and with Secretary of
State John Hay, who saw to it that his principals received covert support. When the revolution came in November 1903, the United States intervened to protect
the rebels, who succeeded in taking over the province, declaring it independent as the Republic of Panama. Bunau - Varilla was initially the Panamanian
representative in the United States, though he was about to be displaced by actual Panamanians, and hastily negotiated a treaty, giving the United States a zone
20 miles (32 km) wide and full authority to pass laws to govern that zone. The Panama Canal Zone (Canal Zone, or Zone) excluded Panama City and Colón, but
included four offshore islands, and permitted the United States to add to the zone any additional lands needed to carry on canal operations.
</item 2>

<item 3>
Myanmar
Myanmar has received extensive military aid from China in the past Myanmar has been a member of ASEAN since 1997. Though it gave up its turn to hold the ASEAN
chair and host the ASEAN Summit in 2006, it chaired the forum and hosted the summit in 2014. In November 2008, Myanmar's political situation with neighbouring
Bangladesh became tense as they began searching for natural gas in a disputed block of the Bay of Bengal. Controversy surrounding the Rohingya population also
remains an issue between Bangladesh and Myanmar.
</item 3>

<item 4>
Australia in the Korean War
The Liberal government of Australia, led by Prime Minister Robert Menzies, immediately responded to the UN resolution by offering military assistance. 17,000
Australians served in the Korean War between 1950 and 1953, and they suffered 339 dead, and 1200 wounded.
</item 4>

<item 5>
Juan Mayr
Juan Mayr Maldonado (born 27 May 1952) is a Colombian photographer and environmentalist currently serving as Ambassador of Colombia to Germany. From 1993 to
1996, Mayr was elected Vice President of the World Conservation Union. In 1998 he became Minister of Environment of Colombia. He has also been president of the
United Nations' conference on Biosafety.
</item 5>

<item 6>
Prime minister
This contrasts with the presidential system, in which the president (or equivalent) is both the head of state and the head of the government. In some
presidential or semi-presidential systems, such as those of France, Russia or South Korea, the prime minister is an official generally appointed by the
president but usually approved by the legislature and responsible for carrying out the directives of the president and managing the civil service. The head of
government of the People's Republic of China is referred to as the Premier of the State Council and the premier of the Republic of China (Taiwan) is also
appointed by the president, but requires no approval by the legislature.
</item 6>

<item 7>
Korean War
On 25 June 1950, the United Nations Security Council unanimously condemned the North Korean invasion of the Republic of Korea, with UN Security Council
Resolution 82. The Soviet Union, a veto-wielding power, had boycotted the Council meetings since January 1950, protesting that the Republic of China (Taiwan),
not the People's Republic of China, held a permanent seat in the UN Security Council. After debating the matter, the Security Council, on 27 June 1950,
published Resolution 83 recommending member states provide military assistance to the Republic of Korea. On 27 June President Truman ordered U.S. air and sea
forces to help the South Korean regime. On 4 July the Soviet Deputy Foreign Minister accused the United States of starting armed intervention on behalf of South
Korea.
</item 7>

<item 8>
Somalis
A referendum was held in neighboring Djibouti (then known as French Somaliland) in 1958, on the eve of Somalia's independence in 1960, to decide whether or not
to join the Somali Republic or to remain with France. The referendum turned out in favour of a continued association with France, largely due to a combined yes
vote by the sizable Afar ethnic group and resident Europeans. There was also widespread vote rigging, with the French expelling thousands of Somalis before the
referendum reached the polls. The majority of those who voted no were Somalis who were strongly in favour of joining a united Somalia, as had been proposed by
Mahmoud Harbi, Vice President of the Government Council. Harbi was killed in a plane crash two years later. Djibouti finally gained its independence from France
in 1977, and Hassan Gouled Aptidon, a Somali who had campaigned for a yes vote in the referendum of 1958, eventually wound up as Djibouti's first president
(1977–1991).
</item 8>

<item 9>
San Marino–Serbia relations
San Marino has an embassy in Belgrade while Serbia covers San Marino from an embassy in Rome. The Ambassador of San Marino to Serbia is Ubaldo Livolsi. The
Ambassador of Serbia to Italy accredited on non-residential basis to San Marino is Sanda Rašković Ivić. Ambassador Livolsi presented his Letters of Credence on
February 2, 2005.
</item 9>

<item 10>
Prime Minister of New Zealand
The Prime Minister of New Zealand (Māori: Te Pirimia o Aotearoa) is the head of government of New Zealand. The incumbent Prime Minister, Jacinda Ardern, leader
of the New Zealand Labour Party, took office on 26 October 2017.
</item 10>

<item 11>
Sino-Indonesian Dual Nationality Treaty
The Sino-Indonesian Dual Nationality Treaty was a bilateral agreement between the People's Republic of China and the Republic of Indonesia that forced Chinese
Indonesians with dual nationality of both countries to choose citizenship of just one. It was signed by Zhou Enlai, Premier and Foreign Minister of China, and
Sunario, Foreign Minister of Indonesia, on 22 April 1955 during the Asian–African Conference in Bandung. Following ratification by both parties, the treaty came
into force on 20 January 1960 after an exchange of the instruments of ratification in Beijing.
</item 11>

<item 12>
History of New Zealand
On 6 February 1840, Hobson and about forty Māori chiefs signed the Treaty of Waitangi at Waitangi in the Bay of Islands. Copies of the Treaty were subsequently
taken around the country to be signed by other chiefs. A significant number refused to sign or were not asked but, in total, more than five hundred Māori
eventually signed.
</item 12>

<item 13>
Fidelia Njeze
Fidelia Akuabata Njeze (born 8 June 1964) is the current Nigerian Ambassador to Switzerland and Liechtenstein. Njeze was previously appointed Nigerian minister
of Aviation on 6 April 2010, when Acting President Goodluck Jonathan announced his new cabinet. Before that appointment, she served as Minister of State for
Agriculture and Water Resources and also Minister of State for Defence in the cabinet of late President Umaru Yar'Adua.
</item 13>

<item 14>
Yosef Sprinzak
Sprinzak was elected to the position of speaker of the provisional parliament on 15 July 1948, a role in which he helped lay the foundations of Israel's
parliamentarism. He was elected to the first Knesset in 1949 as a member of Mapai, and became the Speaker of the new body. He was re-elected and remained
speaker in both the second and third Knessets.
</item 14>

<item 15>
Dwight D. Eisenhower
Eisenhower responded to the French defeat with the formation of the SEATO (Southeast Asia Treaty Organization) Alliance with the U.K., France, New Zealand and
Australia in defense of Vietnam against communism. At that time the French and Chinese reconvened Geneva peace talks; Eisenhower agreed the U.S. would
participate only as an observer. After France and the Communists agreed to a partition of Vietnam, Eisenhower rejected the agreement, offering military and
economic aid to southern Vietnam. Ambrose argues that Eisenhower, by not participating in the Geneva agreement, had kept the U.S out of Vietnam; nevertheless,
with the formation of SEATO, he had in the end put the U.S. back into the conflict.
</item 15>

<item 16>
Indonesia–Timor Leste Commission of Truth and Friendship
The Indonesia–Timor Leste Commission on Truth and Friendship was a truth commission established jointly by the governments of Indonesia and East Timor in August
2005. The commission was officially created to investigate acts of violence that occurred around the independence referendum held in East Timor in 1999 and
sought to find the "conclusive truth" behind the events. After holding private hearings and document reviews, the commission handed in the final report on July
15, 2008 to the presidents of both nations, and was fully endorsed by Indonesian President Susilo Bambang Yudhoyono, providing the first acknowledgement by the
government of Indonesia of the human rights violations committed by state institutions in Timor. The commission is notable for being the first modern truth
commission to be bilateral.
</item 16>

<item 17>
Treaty of Versailles
After the Versailles conference, Democratic President Woodrow Wilson claimed that ``at last the world knows America as the savior of the world! ''However, the
Republican Party, led by Henry Cabot Lodge, controlled the US Senate after the election of 1918, and the senators were divided into multiple positions on the
Versailles question. It proved possible to build a majority coalition, but impossible to build a two - thirds coalition that was needed to pass a treaty.
</item 17>

<item 18>
Egypt
On 18 January 2014, the interim government successfully institutionalised a more secular constitution. The president is elected to a four-year term and may
serve 2 terms. The parliament may impeach the president. Under the constitution, there is a guarantee of gender equality and absolute freedom of thought. The
military retains the ability to appoint the national Minister of Defence for the next 8 years. Under the constitution, political parties may not be based on
"religion, race, gender or geography".
</item 18>

<item 19>
John Kerry
Kerry chaired the Senate Select Committee on POW/MIA Affairs from 1991 to 1993. The committee's report, which Kerry endorsed, stated there was "no compelling
evidence that proves that any American remains alive in captivity in Southeast Asia." In 1994 the Senate passed a resolution, sponsored by Kerry and fellow
Vietnam veteran John McCain, that called for an end to the existing trade embargo against Vietnam; it was intended to pave the way for normalization. In 1995,
President Bill Clinton normalized diplomatic relations with the country of Vietnam.
</item 19>

<item 20>
Josip Broz Tito
Because of its neutrality, Yugoslavia would often be rare among Communist countries to have diplomatic relations with right-wing, anti-Communist governments.
For example, Yugoslavia was the only communist country allowed to have an embassy in Alfredo Stroessner's Paraguay. One notable exception to Yugoslavia's
neutral stance toward anti-communist countries was Chile under Pinochet; Yugoslavia was one of many countries which severed diplomatic relations with Chile
after Salvador Allende was overthrown. Yugoslavia also provided military aid and arms supplies to staunchly anti-Communist regimes such as that of Guatemala
under Kjell Eugenio Laugerud García.
</item 20>

<item 21>
Namibia
Namibia (i/nəˈmɪbiə/, /næˈ-/), officially the Republic of Namibia (German:  Republik Namibia (help·info); Afrikaans: Republiek van Namibië) is a country in
southern Africa whose western border is the Atlantic Ocean. It shares land borders with Zambia and Angola to the north, Botswana to the east and South Africa to
the south and east. Although it does not border Zimbabwe, a part of less than 200 metres of the Zambezi River (essentially a small bulge in Botswana to achieve
a Botswana/Zambia micro-border) separates it from that country. Namibia gained independence from South Africa on 21 March 1990, following the Namibian War of
Independence. Its capital and largest city is Windhoek, and it is a member state of the United Nations (UN), the Southern African Development Community (SADC),
the African Union (AU), and the Commonwealth of Nations.
</item 21>

<item 22>
Israel
Israel operates under a parliamentary system as a democratic republic with universal suffrage. A member of parliament supported by a parliamentary majority
becomes the prime minister—usually this is the chair of the largest party. The prime minister is the head of government and head of the cabinet. Israel is
governed by a 120-member parliament, known as the Knesset. Membership of the Knesset is based on proportional representation of political parties, with a 3.25%
electoral threshold, which in practice has resulted in coalition governments.
</item 22>

<item 23>
1952 Winter Olympics
Thirty nations sent competitors, which was the highest number of participants at a Winter Games. New Zealand and Portugal took part in the Winter Olympic Games
for the first time. Australia, Germany, and Japan returned after a 16-year absence. South Korea, Liechtenstein, and Turkey competed in 1948 but did not
participate in the 1952 Games.
</item 23>

<item 24>
History of Korea
After the end of WWII in 1945, the Allies divided the country into a northern area, protected by the Soviets, and a southern area protected primarily by the
United States. In 1948, when the powers failed to agree on the formation of a single government, this partition became the modern states of North and South
Korea. The peninsula was divided at the 38th Parallel: the ``Republic of Korea ''was created in the south, with the backing of the US and Western Europe, and
the`` Democratic People's Republic of Korea'' in the north, with the backing of the Soviets and the communist People's Republic of China. The new premier of
North Korea, Kim il - Sung launched the Korean War in 1950 in an attempt to reunify the country under Communist rule. After immense material and human
destruction, the conflict ended with a cease - fire in 1953. The two nations officially remain at war because a peace treaty was never signed. Both states were
accepted into the United Nations in 1991.
</item 24>

<item 25>
Muammar Gaddafi
Rising numbers of reformist technocrats attained positions in the country's governance; best known was Gaddafi's son and heir apparent Saif al-Islam Gaddafi,
who was openly critical of Libya's human rights record. He led a group who proposed the drafting of the new constitution, although it was never adopted, and in
October 2009 was appointed to head the PSLC. Involved in encouraging tourism, Saif founded several privately run media channels in 2008, but after criticising
the government they were nationalised in 2009. In October 2010, Gaddafi apologized to African leaders on behalf of Arab nations for their involvement in the
African slave trade.
</item 25>

<item 26>
Frédéric Bintsamou
In April 2007, Bintsamou signed a peace agreement with the central government in Brazzaville. Under the agreement, Bintsamou was to disband his militia in
exchange for a position as a deputy minister responsible for peace and reparations.
</item 26>

<item 27>
Myanmar
The impact of the post-election reforms has been observed in numerous areas, including ASEAN's approval of Myanmar's bid for the position of ASEAN chair in
2014; the visit by United States Secretary of State Hillary Clinton in December 2011 for the encouragement of further progress, which was the first visit by a
Secretary of State in more than fifty years, during which Clinton met with the Burmese president and former military commander Thein Sein, as well as opposition
leader Aung San Suu Kyi; and the participation of Aung San Suu Kyi's National League for Democracy (NLD) party in the 2012 by-elections, facilitated by the
government's abolition of the laws that previously barred the NLD. As of July 2013, about 100 political prisoners remain imprisoned, while conflict between the
Burmese Army and local insurgent groups continues.
</item 27>

<item 28>
Pacific War
The official policy of the U.S. Government is that Thailand was not an ally of the Axis, and that the United States was not at war with Thailand. The policy of
the U.S. Government ever since 1945 has been to treat Thailand not as a former enemy, but rather as a country which had been forced into certain actions by
Japanese blackmail, before being occupied by Japanese troops. Thailand has been treated by the United States in the same way as such other Axis-occupied
countries as Belgium, Czechoslovakia, Denmark, Greece, Norway, Poland, and the Netherlands.
</item 28>

<item 29>
European Union law
[citation needed] Since Ireland refused to consent to changes in the Treaty of Lisbon 2007, there remains one Commissioner for each of the 28 member states,
including the President and the High Representative for Foreign and Security Policy (currently Federica Mogherini). The Commissioners (and most importantly, the
portfolios they will hold) are bargained over intensively by the member states. The Commissioners, as a block, are then subject to a qualified majority vote of
the Council to approve, and majority approval of the Parliament. The proposal to make the Commissioners be drawn from the elected Parliament, was not adopted in
the Treaty of Lisbon. This means Commissioners are, through the appointment process, the unelected subordinates of member state governments.
</item 29>

<item 30>
India–South Korea relations
India -- South Korea relations India South Korea Diplomatic Mission Embassy of India, Seoul, South Korea Embassy of South Korea, New Delhi, India Envoy
Ambassador of India to South Korea Sripriya Ranganathan Ambassador of South Korea to India Shin Bong - kil
</item 30>

<item 31>
2005 NATO Headquarters summit
The 2005 NATO Headquarters summit was a NATO summit held in the NATO Headquarters, Brussels, Belgium on February 22, 2005. During this summit, NATO leaders
reaffirmed their support for building stability in the Balkans, Afghanistan and Iraq, and commit to strengthening the partnership between NATO and the European
Union.
</item 31>

<item 32>
Guinea-Bissau
On the evening of 12 April 2012, members of the country's military staged a coup d'état and arrested the interim president and a leading presidential candidate.
Former vice chief of staff, General Mamadu Ture Kuruma, assumed control of the country in the transitional period and started negotiations with opposition
parties.
</item 32>

<item 33>
East African Community
South Sudan was eventually approved for membership to the bloc in March 2016, and signed a treaty of accession in April 2016. It had six months to ratify the
agreement, which it did on 5 September, at which point it formally acceded to the community. It does not yet participate to the same extent as the other
members.
</item 33>

<item 34>
Germany and the United Nations
Both Germanys were admitted as full members of the United Nations (UN) on 18 September 1973. The two countries eventually merged on 3 October 1990, signifying
an end of the Cold war era. Today, Germany is the third largest contributor to the UN budget, after the United States and Japan, with 190 million US dollars, or
roughly 8% of the UN budget for the 2010 - 11 biennial budget.
</item 34>

<item 35>
Mali
Until the military coup of 22 March 2012 and a second military coup in December 2012, Mali was a constitutional democracy governed by the Constitution of 12
January 1992, which was amended in 1999. The constitution provides for a separation of powers among the executive, legislative, and judicial branches of
government. The system of government can be described as "semi-presidential". Executive power is vested in a president, who is elected to a five-year term by
universal suffrage and is limited to two terms.
</item 35>

<item 36>
Sheikh Mukhtar Mohamed Hussein
Sheikh Mukhtar Mohamed Hussein (, ‎; 1912 – June 12, 2012) was the speaker of the Somali parliament, and briefly an interim President of Somalia in 1969.
</item 36>

<item 37>
University of Kolwezi
The University of Kalemie (UNIKOL) is a public university in the Democratic Republic of the Congo, located in the province of Katanga, city of Kolwezi. At its
creation, it was an "Extension of the University of Lubumbashi", then called "University Centre of Kolwezi (C.U.K.)". Instruction is in French.
</item 37>

<item 38>
Jeffrey Peterson
Philippines Society, a Washington, D.C. based private sector initiative chaired by U.S. Ambassador John Negroponte and former AIG Chairman Maurice "Hank"
Greenberg. A prominent picture of Peterson with Benigno Aquino III, former President of the Philippines, was set at the Malacañang Palace and featured in a 2017
print publication.According to Maricopa County's property records, Peterson owned a residence in the same condominium as Arizona Senator John McCain.
</item 38>

<item 39>
David Dacko
David Dacko (; 24 March 1930 – 20 November 2003) was a Central African politician who served as the 1st President of the Central African Republic from 14 August
1960 to 1 January 1966, and 3rd President from 21 September 1979 to 1 September 1981. After his second removal from power in a "coup d'état" led by General
André Kolingba, he pursued an active career as an opposition politician and presidential candidate with many loyal supporters; Dacko was an important political
figure in the country for over 50 years.
</item 39>

<item 40>
Military history of New Zealand during World War II
There was also a strong sentimental link between the former British colony and the United Kingdom, with many seeing Britain as the ``mother country ''or``
Home''. The New Zealand Prime Minister of the time Michael Joseph Savage summed this up at the outbreak of war with a broadcast on 5 September (largely written
by the Solicitor - General Henry Cornish) that became a popular cry in New Zealand during the war:
</item 40>

<item 41>
Marshall Islands
Legislative power lies with the Nitijela. The upper house of Parliament, called the Council of Iroij, is an advisory body comprising twelve tribal chiefs. The
executive branch consists of the President and the Presidential Cabinet, which consists of ten ministers appointed by the President with the approval of the
Nitijela. The twenty-four electoral districts into which the country is divided correspond to the inhabited islands and atolls. There are currently four
political parties in the Marshall Islands: Aelon̄ Kein Ad (AKA), United People's Party (UPP), Kien Eo Am (KEA) and United Democratic Party (UDP). Rule is shared
by the AKA and the UDP. The following senators are in the legislative body:
</item 41>

<item 42>
Samoa
Fiame Mata'afa Faumuina Mulinu’u II, one of the four highest-ranking paramount chiefs in the country, became Samoa's first Prime Minister. Two other paramount
chiefs at the time of independence were appointed joint heads of state for life. Tupua Tamasese Mea'ole died in 1963, leaving Malietoa Tanumafili II sole head
of state until his death on 11 May 2007, upon which Samoa changed from a constitutional monarchy to a parliamentary republic de facto. The next Head of State,
Tuiatua Tupua Tamasese Efi, was elected by the legislature on 17 June 2007 for a fixed five-year term, and was re-elected unopposed in July 2012.
</item 42>

<item 43>
United Nations Security Council Resolution 1353
United Nations Security Council resolution 1353, adopted unanimously on 13 June 2001, after recalling resolutions 1318 (2000) and 1327 (2000), the Council
agreed on proposals to strengthen the relationship of the United Nations with troop-contributing countries and the Secretariat in peacekeeping operations.
</item 43>

<item 44>
East Timor
Democratic Republic of Timor - Leste Repúblika Demokrátika Timór Lorosa'e (Tetum) República Democrática de Timor - Leste (Portuguese) Flag Coat of arms Motto:
Unidade, Acção, Progresso (Portuguese) Unidade, Asaun, Progresu (Tetum) (English: ``Unity, Action, Progress '') Anthem: Pátria (Portuguese) (English:``
Fatherland'') Capital and largest city Dili 8 ° 20 ′ S 125 ° 20 ′ E ﻿ / ﻿ 8.34 ° S 125.34 ° E ﻿ / - 8.34; 125.34 Coordinates: 8 ° 20 ′ S 125 ° 20 ′ E ﻿ / ﻿ 8.34
° S 125.34 ° E ﻿ / - 8.34; 125.
</item 44>

<item 45>
Dissolution of the Soviet Union
On December 7, 1989, the Communist Party of Lithuania under the leadership of Algirdas Brazauskas, split from the Communist Party of the Soviet Union and
abandoned its claim to have a constitutional ``leading role ''in politics. A smaller loyalist faction of the Communist Party, headed by hardliner Mykolas
Burokevičius, was established and remained affiliated with the CPSU. However, Lithuania's governing Communist Party was formally independent from Moscow's
control -- a first for Soviet Republics and a political earthquake that prompted Gorbachev to arrange a visit to Lithuania the following month in a futile
attempt to bring the local party back under control. The following year, the Communist Party lost power altogether in multiparty parliamentary elections which
had caused Vytautas Landsbergis to become the first non-Communist president of Lithuania since its forced incorporation into the USSR.
</item 45>

<item 46>
Greece
According to the Constitution, executive power is exercised by the President of the Republic and the Government. From the Constitutional amendment of 1986 the
President's duties were curtailed to a significant extent, and they are now largely ceremonial; most political power thus lies in the hands of the Prime
Minister. The position of Prime Minister, Greece's head of government, belongs to the current leader of the political party that can obtain a vote of confidence
by the Parliament. The President of the Republic formally appoints the Prime Minister and, on his recommendation, appoints and dismisses the other members of
the Cabinet.
</item 46>

<item 47>
Kingdom of Iceland
On 1 December 1918, the Act of Union, an agreement with Denmark, recognized Iceland as a fully sovereign state, an independent country in personal union with
Denmark through a common monarch. The Kingdom of Iceland established its own flag and coat of arms and asked that Denmark represent its foreign affairs and
defence interests on its behalf while retaining full control over its foreign affairs and defence. Iceland opened its first Embassy in 1920. The Act would be
reviewed in 1940 and could be revoked three years later if agreement to continue it could not be reached.
</item 47>

<item 48>
Rhodesian Front
Following the elections leading to the country's independence in 1980, as the Republic of Zimbabwe, the RF won all 20 parliamentary seats reserved for whites in
the power-sharing agreement that it had forged. On June 6, 1981, the party changed its name to the Republican Front, and on July 21, 1984 it became the
Conservative Alliance of Zimbabwe. Eleven of its twenty parliamentarians defected over the following four years, but the party again won 15 of the 20
parliamentary seats reserved for whites in the 1985 election. In 1986, the CAZ opened its membership to Zimbabweans of all races. In 1987 the ruling government
abolished all reserved seats for whites.  When these were abolished many white MPs became independents or joined the ruling ZANU party.
</item 48>

<item 49>
Samoa
After repeated efforts by the Samoan independence movement, the New Zealand Western Samoa Act 1961 of 24 November 1961 granted Samoa independence effective 1
January 1962, upon which the Trusteeship Agreement terminated. Samoa also signed a friendship treaty with New Zealand. Samoa, the first small-island country in
the Pacific to become independent, joined the Commonwealth of Nations on 28 August 1970. While independence was achieved at the beginning of January, Samoa
annually celebrates 1 June as its independence day.
</item 49>

<item 50>
Dwight D. Eisenhower
In late 1954, Gen. J. Lawton Collins was made ambassador to "Free Vietnam" (the term South Vietnam came into use in 1955), effectively elevating the country to
sovereign status. Collins' instructions were to support the leader Ngo Dinh Diem in subverting communism, by helping him to build an army and wage a military
campaign. In February 1955, Eisenhower dispatched the first American soldiers to Vietnam as military advisors to Diem's army. After Diem announced the formation
of the Republic of Vietnam (RVN, commonly known as South Vietnam) in October, Eisenhower immediately recognized the new state and offered military, economic,
and technical assistance.
</item 50>

<item 51>
Speaker of the New Zealand House of Representatives
In New Zealand, the Speaker of the House of Representatives (Māori: Te Mana Whakawā o te Whare) is the individual who chairs the country's legislative body, the
New Zealand House of Representatives. The individual who holds the position is elected by members of the House from among their number in the first session
after each general election. The current Speaker is Trevor Mallard, who was initially elected on 7 November 2017.
</item 51>

<item 52>
East Timor
34 ° S 125.34 ° E ﻿ / - 8.34; 125.34 Official languages Tetum Portuguese National languages 15 languages (show) Atauru Baikeno Bekais Bunak Fataluku Galoli
Habun Idalaka Kawaimina Kemak Makalero Makasae Makuva Mambai Tokodede Religion (2010) 96.9% Roman Catholic 3.1% other religions Demonym East Timorese Timorese
Maubere (informal) Government Unitary semi-presidential constitutional republic President Francisco Guterres Prime Minister Mari Alkatiri Legislature National
Parliament Formation Portuguese Timor 16th century Independence declared 28 November 1975 Annexation by Indonesia 17 July 1976 Administered by UNTAET 25 October
1999 Independence restored 20 May 2002 Area Total 15,410 km (5,950 sq mi) (154th) Water (%) negligible Population 2015 census 1,167,242 Density 78 / km (202.0 /
sq mi) GDP (PPP) 2017 estimate Total $4.567 billion Per capita $5,
</item 52>

<item 53>
Panama Canal Zone
The Panamanians were minded to disavow the treaty, but Bunau - Varilla told the new government that if Panama did not agree, the United States would withdraw
its protection and make the best terms it could with Colombia. The Panamanians agreed, even adding a provision to the new constitution, at US request, allowing
the larger nation to intervene to preserve public order.
</item 53>

<item 54>
National Antarctic Program
Till date 48 countries have signed the Antarctic Treaty which was drafted and negotiated back in 1959. Out of these, only 28 countries have the Consultative
status i.e. these Parties have the right to participate in Antarctic Treaty Consultative Meetings (ATCM) and are accordingly known as Consultative Parties and
their presence in Antarctica is shown by carrying substantial research there.
</item 54>

<item 55>
Leaders of the Vietnam War
He left his country on a French steamer in 1911 and traveled extensively around the world participating actively in the Communist International before returning
to Vietnam in 1941. He then organized and led the Viet Minh to fight for Vietnamese Independence. He became more popular for his declaration of Vietnam
independence from France, which paraphrased a part of the U.S declaration of independence that says ``All men are created equal... ''Since 1945, he became a
prime minister and president of the Democratic Republic of Vietnam (North Vietnam). In the late 1950s, Ho Chi Minh organized another communist guerrilla
movement widely known as Viet Cong in South Vietnam.
</item 55>

<item 56>
George VI
In May and June 1939, the King and Queen toured Canada and the United States. From Ottawa, the royal couple were accompanied throughout by Canadian Prime
Minister William Lyon Mackenzie King, to present themselves in North America as King and Queen of Canada. George was the first reigning monarch of Canada to
visit North America, although he had been to Canada previously as Prince Albert and as Duke of York. Both Governor General of Canada Lord Tweedsmuir and
Mackenzie King hoped that the King's presence in Canada would demonstrate the principles of the Statute of Westminster 1931, which gave full sovereignty to the
British Dominions. On 19 May, George VI personally accepted and approved the Letter of Credence of the new U.S. Ambassador to Canada, Daniel Calhoun Roper; gave
Royal Assent to nine parliamentary bills; and ratified two international treaties with the Great Seal of Canada. The official royal tour historian, Gustave
Lanctot, wrote "the Statute of Westminster had assumed full reality" and George gave a speech emphasising "the free and equal association of the nations of the
Commonwealth".
</item 56>

<item 57>
Myanmar
For most of its independent years, the country has been engrossed in rampant ethnic strife and Burma's myriad ethnic groups have been involved in one of the
world's longest-running ongoing civil wars. During this time, the United Nations and several other organisations have reported consistent and systematic human
rights violations in the country. In 2011, the military junta was officially dissolved following a 2010 general election, and a nominally civilian government
was installed. While former military leaders still wield enormous power in the country, Burmese Military have taken steps toward relinquishing control of the
government. This, along with the release of Aung San Suu Kyi and political prisoners, has improved the country's human rights record and foreign relations, and
has led to the easing of trade and other economic sanctions. There is, however, continuing criticism of the government's treatment of the Muslim Rohingya
minority and its poor response to the religious clashes. In the landmark 2015 election, Aung San Suu Kyi's party won a majority in both houses, ending military
rule.
</item 57>

<item 58>
Kiwil
Kiwil began his career as a stand-up comedian and film actor in Indonesia. He has since appeared in the films "Tulalit", "Paku Kuntilanak", "Setan Budeg", and
"Nenek Gayung". Kiwil also become one of the cast of the Indonesian comedy show "Yuk Keep Smile".
</item 58>

<item 59>
North American Free Trade Agreement
Prior to sending it to the United States Senate Clinton added two side agreements, The North American Agreement on Labor Cooperation (NAALC) and the North
American Agreement on Environmental Cooperation (NAAEC), to protect workers and the environment, plus allay the concerns of many House members. It also required
U.S. partners to adhere to environmental practices and regulations similar to its own.
</item 59>

<item 60>
Somalis
Following World War II, Britain retained control of both British Somaliland and Italian Somaliland as protectorates. In 1945, during the Potsdam Conference, the
United Nations granted Italy trusteeship of Italian Somaliland, but only under close supervision and on the condition — first proposed by the Somali Youth
League (SYL) and other nascent Somali political organizations, such as Hizbia Digil Mirifle Somali (HDMS) and the Somali National League (SNL) — that Somalia
achieve independence within ten years. British Somaliland remained a protectorate of Britain until 1960.
</item 60>

<item 61>
Foreign relations of France
François Mitterrand, a Socialist, emphasized European unity and the preservation of France's special relationships with its former colonies in the face of
``Anglo - Saxon influence. ''A part of the enacted policies was formulated in the Socialist Party's 110 Propositions for France, the electoral program for the
1981 presidential election. He had a warm and effective relationship with the conservative German Chancellor Helmut Kohl. They promoted French - German
bilateralism in Europe And strengthened military cooperation between the two countries.
</item 61>

<item 62>
Nigeria
The new head of state, Ibrahim Babangida, declared himself president and commander in chief of the armed forces and the ruling Supreme Military Council. He set
1990 as the official deadline for a return to democratic governance. Babangida's tenure was marked by a flurry of political activity: he instituted the
International Monetary Fund's Structural Adjustment Program (SAP) to aid in the repayment of the country's crushing international debt, which most federal
revenue was dedicated to servicing. He enrolled Nigeria in the Organisation of the Islamic Conference, which aggravated religious tensions in the country.
</item 62>

<item 63>
Saint Helena
There are fifteen seats in the Legislative Council of Saint Helena, a unicameral legislature, in addition to a Speaker and a Deputy Speaker. Twelve of the
fifteen members are elected in elections held every four years. The three ex officio members are the Chief Secretary, Financial Secretary and Attorney General.
The Executive Council is presided over by the Governor, and consists of three ex officio officers and five elected members of the Legislative Council appointed
by the Governor. There is no elected Chief Minister, and the Governor acts as the head of government. In January 2013 it was proposed that the Executive Council
would be led by a "Chief Councillor" who would be elected by the members of the Legislative Council and would nominate the other members of the Executive
Council. These proposals were put to a referendum on 23 March 2013 where they were defeated by 158 votes to 42 on a 10% turnout.
</item 63>

<item 64>
United Nations Security Council Resolution 862
United Nations Security Council resolution 862, adopted unanimously on 31 August 1993, after recalling resolutions 841 (1993), 861 (1993) and an agreement
between the President of Haiti and the Commander-in-Chief of the Armed Forces of Haiti, the Council reaffirmed the international community's commitment to a
solution in Haiti and discussed the establishment of a new police force in Haiti under a proposed United Nations Mission in Haiti (UNMIH).
</item 64>

<item 65>
Embassy of the Philippines, Bandar Seri Begawan
The Embassy of the Philippines in Bandar Seri Begawan is the diplomatic mission of the Republic of the Philippines to the Sultanate of Brunei. Opened in 1984
after Brunei gained independence from the United Kingdom, it is currently located in the Diplomatic Enclave of Bandar Seri Begawan, behind the offices of the
country's Ministry of Culture, Youth and Sports.
</item 65>

<item 66>
Dwight D. Eisenhower
Two controversies during the campaign tested him and his staff, but did not affect the campaign. One involved a report that Nixon had improperly received funds
from a secret trust. Nixon spoke out adroitly to avoid potential damage, but the matter permanently alienated the two candidates. The second issue centered on
Eisenhower's relented decision to confront the controversial methods of Joseph McCarthy on his home turf in a Wisconsin appearance. Just two weeks prior to the
election, Eisenhower vowed to go to Korea and end the war there. He promised to maintain a strong commitment against Communism while avoiding the topic of NATO;
finally, he stressed a corruption-free, frugal administration at home.
</item 66>

<item 67>
Soviet Union–United States relations
The relations between the United States of America and the Union of Soviet Socialist Republics (1922 -- 1991) succeeded the previous relations from 1776 to 1917
and predate today's relations that began in 1992. Full diplomatic relations between the two countries were established late due to mutual hostility. During
World War II, the two countries were briefly allies. At the end of the war, the first signs of post-war mistrust and hostility began to appear between the two
countries, escalating into the Cold War; a period of tense hostile relations, with periods of détente.
</item 67>

<item 68>
Father of the Nation
In postcolonial Africa, "father of the nation" was a title used by many leaders both to refer to their role in the independence movement as a source of
legitimacy, and to use paternalist symbolism as a source of continued popularity. On Joseph Stalin's seventieth birthday in 1949, he was bestowed with the title
"Father of Nations" for his establishment of "people's democracies" in countries occupied by the USSR after World War II.The title "Father of the Nation" is
sometimes politically contested. The 1972 Constitution of Bangladesh declared Sheikh Mujibur Rahman to be "father of the nation". The BNP government removed
this in 2004, to the protests of the oppostition Awami League, led by Rahman's daughter Sheikh Hasina. A motion in the Parliament of Slovakia to proclaim
controversial pre-war leader Andrej Hlinka "father of the nation" barely failed in September 2007.
</item 68>

<item 69>
Warsaw Pact
The eight member countries of the Warsaw Pact pledged the mutual defense of any member who would be attacked. Relations among the treaty signatories were based
upon mutual non-intervention in the internal affairs of the member countries, respect for national sovereignty, and political independence. However, almost all
governments of those member states were indirectly controlled by the Soviet Union.
</item 69>

<item 70>
United Nations General Assembly resolution ES-10/L.22
On 6 December 2017, US President Donald Trump said that he would recognise Jerusalem as Israel's capital and begin the process of moving the embassy from Tel
Aviv to Jerusalem. This was a departure from previous Security Council resolutions and prevailing international norms (where no state either recognises
Jerusalem as a national capital nor has an embassy there).
</item 70>

<item 71>
Primus inter pares
Various modern figures such as the Chair of the Federal Reserve, the prime minister of parliamentary regimes, the Federal President of Switzerland, the Chief
Justice of the United States, the Archbishop of Canterbury of the Anglican Communion and the Ecumenical Patriarch of the Eastern Orthodox Church fall under both
senses: bearing higher status and various additional powers while remaining still merely equal to their peers in important senses.
</item 71>

<item 72>
Warsaw Pact
On 25 February 1991, the Pact was declared at an end at a meeting of defense and foreign ministers from the remaining member states meeting in Hungary. On 1
July 1991, the Czechoslovak President Václav Havel formally declared an end to the Warsaw Treaty Organization of Friendship, Co-operation, and Mutual Assistance
which had been established in 1955. The USSR itself was dissolved in December 1991.
</item 72>

<item 73>
Great power
The victorious great powers also gained an acknowledgement of their status through permanent seats at the League of Nations Council, where they acted as a type
of executive body directing the Assembly of the League. However, the Council began with only four permanent members—the United Kingdom, France, Italy, and
Japan—because the United States, meant to be the fifth permanent member, left because the US Senate voted on 19 March 1920 against the ratification of the
Treaty of Versailles, thus preventing American participation in the League.
</item 73>

<item 74>
Germany
The German government sees development policy as a joint responsibility of the international community. It was the world's third biggest aid donor in 2009 after
the United States and France.In 1999, Chancellor Gerhard Schröder's government defined a new basis for German foreign policy by taking part in the NATO
decisions surrounding the Kosovo War and by sending German troops into combat for the first time since 1945. The governments of Germany and the United States
are close political allies. Cultural ties and economic interests have crafted a bond between the two countries resulting in Atlanticism.
</item 74>

<item 75>
Rugby League Tri-Nations
The Rugby League Tri-Nations (known as the Gillette Tri-Nations for sponsorship reasons) was a rugby league tournament involving the top three teams in the
sport: Australia, Great Britain and New Zealand and is the predecessor of today's Rugby League Four Nations.
</item 75>

<item 76>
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
</item 76>

<item 77>
Kellogg–Briand Pact
The Kellogg–Briand Pact (or Pact of Paris, officially General Treaty for Renunciation of War as an Instrument of National Policy) is a 1928 international
agreement in which signatory states promised not to use war to resolve "disputes or conflicts of whatever nature or of whatever origin they may be, which may
arise among them". Parties failing to abide by this promise "should be denied of the benefits furnished by [the] treaty". It was signed by Germany, France, and
the United States on 27 August 1928, and by most other states soon after. Sponsored by France and the U.S., the Pact renounced the use of war and calls for the
peaceful settlement of disputes. Similar provisions were incorporated into the Charter of the United Nations and other treaties and it became a stepping-stone
to a more activist American policy. It is named after its authors, United States Secretary of State Frank B. Kellogg and French foreign minister Aristide
Briand. The pact was concluded outside the League of Nations and remains in effect.
</item 77>

<item 78>
Kenya
Kenya is a presidential representative democratic republic. The president is both the head of state and head of government, and of a multi-party system.
Executive power is exercised by the government. Legislative power is vested in both the government and the National Assembly and the Senate. The Judiciary is
independent of the executive and the legislature. There was growing concern especially during former president Daniel arap Moi's tenure that the executive was
increasingly meddling with the affairs of the judiciary.Kenya has a high degree of corruption according to Transparency International's Corruption Perception
Index (CPI), a metric which attempts to gauge the prevalence of public sector corruption in various countries. In 2012, the nation placed 139th out of 176 total
countries in the CPI, with a score of 27/100. However, there are several rather significant developments with regards to curbing corruption from the Kenyan
government, for instance, the establishment of a new and independent Ethics and Anti-Corruption Commission (EACC).
</item 78>

<item 79>
United Nations Security Council Resolution 1264
United Nations Security Council resolution 1264, adopted unanimously on 15 September 1999, after recalling previous resolutions on East Timor (Timor-Leste), the
Council authorised the establishment of the multinational International Force for East Timor (INTERFET) to restore peace and security in the territory,
facilitate humanitarian assistance and protect the United Nations Mission in East Timor (UNAMET).
</item 79>

<item 80>
Estanislau da Silva
After Timor Leste achieved independence in 2002, Da Silva was appointed as the country's first Minister for Agriculture, Forestry and Fisheries. On 10 July
2006, he was sworn in as the First Deputy Prime Minister of Timor Leste. He was sworn in as the acting Prime Minister on 19 May 2007 to replace José Ramos-Horta
who had been elected President of the young nation. He left office when Xanana Gusmão was sworn in as Prime Minister on 8 August 2007, following the June 2007
parliamentary election.
</item 80>

<item 81>
Governor-General of the Philippines
Governor - General of the Philippines Residence Fort San Pedro (1565 -- 1572) Palacio del Gobernador (1572 -- 1863) Malacañang Palace (1863 -- 1945) Mansion
House (1942 -- 1945) Appointer Viceroy of New Spain Monarch of Spain Monarch of Great Britain President of the United States Emperor of Japan Precursor Various,
the barangay system Formation 27 April 1565 First holder Miguel López de Legazpi (under Spain) Dawsonne Drake (under Great Britain) Wesley Merritt (under the
United States) Masaharu Homma (under Japan) Final holder Diego de los Ríos (under Spain) Dawsonne Drake (under Great Britain) Frank Murphy (under the United
States) Tomoyuki Yamashita (under Japan) Abolished 6 October 1945 Succession President of the Philippines
</item 81>

<item 82>
United Nations Security Council
The Security Council consists of fifteen members. The great powers that were the victors of World War II -- the Soviet Union (now represented by the Russian
Federation), the United Kingdom, France, the Republic of China (now represented by the People's Republic of China), and the United States -- serve as the body's
five permanent members. These permanent members can veto any substantive Security Council resolution, including those on the admission of new member states or
candidates for Secretary - General. The Security Council also has 10 non-permanent members, elected on a regional basis to serve two - year terms. The body's
presidency rotates monthly among its members.
</item 82>

<item 83>
Josip Broz Tito
On 7 April 1963, the country changed its official name to the Socialist Federal Republic of Yugoslavia. Reforms encouraged private enterprise and greatly
relaxed restrictions on freedom of speech and religious expression. Tito subsequently went on a tour of the Americas. In Chile, two government ministers
resigned over his visit to that country. In the autumn of 1960 Tito met President Dwight D. Eisenhower at the United Nations General Assembly meeting. Tito and
Eisenhower discussed a range of issues from arms control to economic development. When Eisenhower remarked that Yugoslavia's neutralism was "neutral on his
side", Tito replied that neutralism did not imply passivity but meant "not taking sides".
</item 83>

<item 84>
President of Sierra Leone
As the head of the executive branch of the Sierra Leone government, the president implements laws passed by parliament. The president has influence, especially
over members of the party of the President in the legislative branch of Parliament. The president constitutionally appoints judges of the Sierra Leone Judicial
branch, including judges of the high court, the court of appeals and the Supreme Court. The president heads a Cabinet of ministers, which must be approved by
the Parliament. The president is the most famous, the most powerful, and the most influential person in the Government of Sierra Leone. The President of Sierra
Leone is addressed as His Excellency. The current President of Sierra Leone is Rt. Brigadier Julius Maada Bio.
</item 84>

<item 85>
Potsdam Conference
The Potsdam Conference (German: Potsdamer Konferenz) was held at Cecilienhof, the home of Crown Prince Wilhelm, in Potsdam, occupied Germany, from 17 July to 2
August 1945. (In some older documents it is also referred to as the Berlin Conference of the Three Heads of Government of the USSR, USA and UK.) Participants
were the Soviet Union, the United Kingdom, and the United States. The three powers were represented by Communist Party General Secretary Joseph Stalin, Prime
Ministers Winston Churchill and, later, Clement Attlee, and President Harry S. Truman.
</item 85>

<item 86>
Gandhi–Irwin Pact
The Gandhi Irwin Pact was a political agreement signed by Mahatma Gandhi and the then Viceroy of India, Lord Irwin on 5 March 1931 before the second Round Table
Conference in London. Before this, the viceroy Lord Irwin announced in October 1929, a vague offer of 'dominion status' for India in an unspecified future and a
Round Table Conference to discuss a future constitution. The second round table conference which was held in 1931.
</item 86>

<item 87>
Portugal
This in turn led to the establishment of the right-wing dictatorship of the Estado Novo under António de Oliveira Salazar in 1933. Portugal was one of only five
European countries to remain neutral in World War II. From the 1940s to the 1960s, Portugal was a founding member of NATO, OECD and the European Free Trade
Association (EFTA). Gradually, new economic development projects and relocation of mainland Portuguese citizens into the overseas provinces in Africa were
initiated, with Angola and Mozambique, as the largest and richest overseas territories, being the main targets of those initiatives. These actions were used to
affirm Portugal's status as a transcontinental nation and not as a colonial empire.
</item 87>

<item 88>
United Nations Population Fund
In January 2009 President Barack Obama restored US funding to UNFPA, saying in a public statement that he would "look forward to working with Congress to
restore US financial support for the UN Population Fund. By resuming funding to UNFPA, the US will be joining 180 other donor nations working collaboratively to
reduce poverty, improve the health of women and children, prevent HIV/AIDS and provide family planning assistance to women in 154 countries."
</item 88>

<item 89>
British Togoland
Following the Second World War, the political status of British Togoland changed – it became a United Nations Trust Territory, although still administered by
the United Kingdom. During the decolonization of Africa, a plebiscite was organised in British Togoland in May 1956 to decide the future of the territory. A
majority of voters taking part voted to merge the territory with the neighbouring Gold Coast, a British Crown colony.
</item 89>

<item 90>
Tuvalu
In 2014 attention was drawn to an appeal to the New Zealand Immigration and Protection Tribunal against the deportation of a Tuvaluan family on the basis that
they were "climate change refugees", who would suffer hardship resulting from the environmental degradation of Tuvalu. However the subsequent grant of residence
permits to the family was made on grounds unrelated to the refugee claim. The family was successful in their appeal because, under the relevant immigration
legislation, there were "exceptional circumstances of a humanitarian nature" that justified the grant of resident permits as the family was integrated into New
Zealand society with a sizeable extended family which had effectively relocated to New Zealand. Indeed, in 2013 a claim of a Kiribati man of being a "climate
change refugee" under the Convention relating to the Status of Refugees (1951) was determined by the New Zealand High Court to be untenable as there was no
persecution or serious harm related to any of the five stipulated Refugee Convention grounds. Permanent migration to Australia and New Zealand, such as for
family reunification, requires compliance with the immigration legislation of those countries.
</item 90>

<item 91>
Modern history
In 1912, the Republic of China was established and Sun Yat-sen was inaugurated in Nanjing as the first Provisional President. But power in Beijing already had
passed to Yuan Shikai, who had effective control of the Beiyang Army, the most powerful military force in China at the time. To prevent civil war and possible
foreign intervention from undermining the infant republic, leaders agreed to Army's demand that China be united under a Beijing government. On March 10, in
Beijing, Shikai was sworn in as the second Provisional President of the Republic of China.
</item 91>

<item 92>
Republic of the Congo
The Republic of the Congo ( , ), also known as Congo-Brazzaville, the Congo Republic, West Congo, ROC or simply the Congo, is a country located in the western
coast of Central Africa. It is bordered by five countries: Gabon to its west; Cameroon to its northwest and the Central African Republic to its northeast; the
Democratic Republic of the Congo to the southeast and the Angolan exclave of Cabinda to its south; and the Atlantic Ocean to its southwest.
</item 92>

<item 93>
Warsaw Pact
In July 1963 the Mongolian People's Republic asked to join the Warsaw Pact under Article 9 of the treaty. For this purpose a special protocol should have been
taken since the text of the treaty applied only to Europe. Due to the emerging Sino-Soviet split, Mongolia remained on observer status. Soviet stationing troops
were agreed to stay in Mongolia from 1966.
</item 93>

<item 94>
List of heads of state of South Africa
No State President (Birth -- Death) Portrait Tenure Elected Political affiliation (at time of appointment) Prime Minister Took office Left office Charles
Robberts Swart (1894 -- 1982) 31 May 1961 1 June 1967 (resigned.) -- National Party Verwoerd Vorster -- Eben Dönges (1898 -- 1968) Elected but did not take
office because of illness National Party -- Jozua François Naudé (1889 -- 1969) 1 June 1967 10 April 1968 -- National Party Vorster Jacobus Johannes Fouché
(1898 -- 1980) 10 April 1968 9 April 1975 -- National Party Vorster -- Johannes de Klerk (1903 -- 1979) 9 April 1975 19 April 1975 -- National Party Vorster
Nico Diederichs (1903 -- 1978) 19 April 1975 21 August 1978 (died in office.)
</item 94>

<item 95>
List of Oceanian countries by GDP (nominal)
- New Zealand 198,100 35,200 174,845 37,108.005 Palau 16,300 276 15,260.417 Papua New Guinea 16,060 2,400 28,022 3,542.097 Samoa 826 5,200 1,046 5,368.510
Solomon Islands 1,155 1,900 1,198 1,995.697 Tonga 454 4,900 557 5,332.190 Tuvalu 3,300 39 3,566.816 Vanuatu 812 3,300 723 2,631.360
</item 95>

<item 96>
Sisowath Monireth
Prince Sisowath Monireth (; November 25, 1909 – September 1975) was Prime Minister of Cambodia, during the French Protectorate Period, from October 17, 1945 to
December 15, 1946. One of the most prominent members of the Sisowath line of the royal family at the time, he had earlier been passed over for the throne by the
French authorities in favor of Norodom Sihanouk, whom they considered to be more pliable. The prince, however, remained heir to the throne under Sihanouk's
reign.
</item 96>

<item 97>
Republic of the Congo
The Republic of the Congo (French: République du Congo), also known as the Congo - Brazzaville, the Congo Republic, West Congo, the former French Congo, or
simply the Congo, is a country in Central Africa. It is bordered by five countries: Gabon and the Atlantic Ocean to the west; Cameroon to the northwest; the
Central African Republic to the northeast; the Democratic Republic of the Congo to the east and south; and the Angolan exclave of Cabinda to the southwest.
</item 97>

<item 98>
Territory of Papua
In 1949, the Territory and the Territory of New Guinea were established in an administrative union by the name of the Territory of Papua and New Guinea. That
administrative union was renamed as Papua New Guinea in 1971. Notwithstanding that it was part of an administrative union, the Territory of Papua at all times
retained a distinct legal status and identity; it was a Possession of the Crown whereas the Territory of New Guinea was initially a League of Nations mandate
territory and subsequently a United Nations trust territory. This important legal and political distinction remained until the advent of the Independent State
of Papua New Guinea in 1975.
</item 98>

<item 99>
Great power
When World War II started in 1939, it divided the world into two alliances—the Allies (the United Kingdom and France at first in Europe, China in Asia since
1937, followed in 1941 by the Soviet Union, the United States); and the Axis powers consisting of Germany, Italy and Japan.[nb 1] During World War II, the
United States, United Kingdom, and Soviet Union controlled Allied policy and emerged as the "Big Three". The Republic of China and the Big Three were referred
as a "trusteeship of the powerful"  and were recognized as the Allied "Big Four" in Declaration by United Nations in 1942. These four countries were referred as
the "Four Policemen" of the Allies and considered as the primary victors of World War II. The importance of France was acknowledged by their inclusion, along
with the other four, in the group of countries allotted permanent seats in the United Nations Security Council.
</item 99>

<item 100>
List of heads of state of South Africa
-- National Party Vorster -- Marais Viljoen (1915 -- 2007) 21 August 1978 10 October 1978 -- National Party Vorster Botha B.J. Vorster (1915 -- 1983) 10 October
1978 4 June 1979 (resigned.) -- National Party Botha 5 Marais Viljoen (1915 -- 2007) 4 June 1979 19 June 1979 -- National Party Botha 19 June 1979 3 September
1984
</item 100>
=== END ITEM id=5c7c5b44ec757f68 ===
