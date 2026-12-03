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

=== ITEM id=cedd3f7accfc909d ===
Gold sentences and facts:
Sentence 0: Serbian (српски / srpski, pronounced [sr̩̂pskiː]) is the standardized variety of the Serbo-Croatian language mainly used by Serbs. It is the official language of Serbia, co-official in the territory of Kosovo, and one of the three official languages of Bosnia and Herzegovina. In addition, it is a recognized minority language in Montenegro, where it is spoken by the relative majority of the population, as well as in Croatia, North Macedonia, Romania, Hungary, Slovakia, and the Czech Republic.
  Fact 0.0: Serbian is the standardized variety of the Serbo-Croatian language mainly used by Serbs.
  Fact 0.1: Serbian is the official language of Serbia.
  Fact 0.2: Serbian is co-official in the territory of Kosovo.
  Fact 0.3: Serbian is one of the three official languages of Bosnia and Herzegovina.
  Fact 0.4: Serbian is a recognized minority language in Montenegro, where it is spoken by the relative majority of the population.
  Fact 0.5: Serbian is a recognized minority language in Croatia, North Macedonia, Romania, Hungary, Slovakia, and the Czech Republic.
Sentence 1: Media in Pristina have followed all elections held in Kosova, especially a great impact was noted in Kosova local elections, 2013,where media dedicated most of their time in political debates,advertisements and political parties programs.
  Fact 1.0: Media in Pristina have followed all elections held in Kosova.
  Fact 1.1: Media in Pristina had a great impact on the Kosova local elections of 2013.
  Fact 1.2: In the Kosova local elections of 2013, media in Pristina dedicated most of their time to political debates, advertisements and political parties' programs.
Sentence 2: Olivera Marković (née Đorđević; ; 3 May 1925 – 2 July 2011) was a Serbian actress. She appeared in 170 films and television shows between 1946 and 2005. She won the Golden Arena for Best Actress in 1964 for her role in "Službeni položaj".
  Fact 2.0: Olivera Marković was born Đorđević.
  Fact 2.1: Olivera Marković was born on 3 May 1925 and died on 2 July 2011.
  Fact 2.2: Olivera Marković was a Serbian actress.
  Fact 2.3: Olivera Marković appeared in 170 films and television shows between 1946 and 2005.
  Fact 2.4: Olivera Marković won the Golden Arena for Best Actress in 1964.
  Fact 2.5: Olivera Marković won the Golden Arena for her role in 'Službeni položaj'.

Retrieved items:
<item 1>
Republic of the Congo
The capital, Brazzaville, is located on the Congo River, in the south of the country, immediately across from Kinshasa, the capital of the Democratic Republic
of the Congo.
</item 1>

<item 2>
Olivera Katarina
As a child, Olivera Katarina attended piano and ballet lessons. In 1959, she went to Paris and enrolled the Alliance Française school in order to improve her
French language skills. Olivera Katarina initially enrolled the University of Belgrade Faculty of Law before switching to the Faculty of Dramatic Arts. Among
her mates at the Faculty of Dramatic Arts were Milena Dravić and Petar Kralj.
</item 2>

<item 3>
Czech language
The languages have not undergone the deliberate highlighting of minor linguistic differences in the name of nationalism as has occurred in the Bosnian, Serbian
and Croatian standards of Serbo-Croatian. However, most Slavic languages (including Czech) have been distanced in this way from Russian influences because of
widespread public resentment against the former Soviet Union (which occupied Czechoslovakia in 1968). Czech and Slovak form a dialect continuum, with great
similarity between neighboring Czech and Slovak dialects. (See "Dialects" below.)
</item 3>

<item 4>
Kinyarwanda
Kinyarwanda (), known as Urufumbira in Kisoro, Uganda, is an official language of Rwanda and a dialect of the Rwanda-Rundi language spoken by at least 12
million people in Rwanda, Eastern Democratic Republic of the Congo and adjacent parts of southern Uganda (the mutually intelligible Kirundi dialect is the
official language of neighbouring Burundi). Kinyabwisha and Kinyamulenge are the mutually intelligible dialects spoken in North Kivu and South Kivu provinces of
neighbouring DR Congo.
</item 4>

<item 5>
Battle of Osijek
The Battle of Osijek () was the artillery bombardment of the Croatian city of Osijek by the Yugoslav People's Army (JNA) which took place from August 1991 to
June 1992 during the Croatian War of Independence. Shelling peaked in late November and December 1991, then diminished in 1992 after the Vance plan was accepted
by the combatants. Airstrikes and attacks by JNA infantry and armored units against targets in the city accompanied the bombardment, which caused approximately
800 deaths and resulted in a large portion of the city's population leaving. Croatian sources estimated that 6,000 artillery shells were fired against Osijek
over the period.
</item 5>

<item 6>
KKVU
KKVU (104.5 FM, "U 104.5") is a commercial radio station licensed to Stevensville, Montana, serving the Missoula, Montana area, owned by Simmons Media Ventures,
LLC, through licensee Missoula Broadcasting Company, LLC. KKVU airs an Adult Top 40 music format.
</item 6>

<item 7>
Vuk Obradović
Vuk Obradović (April 11, 1947 in the village of Kondželj, Serbia – February 13, 2008 in Belgrade) was a Serbian general and politician. He was one of the
leaders of the Democratic Opposition of Serbia in the Bulldozer Revolution in October 2000.
</item 7>

<item 8>
The White Suit
The White Suit () is a 1999 Serbian language film directed by Lazar Ristovski. It was a co-production between the United Kingdom and Federal Republic of
Yugoslavia. It was Yugoslavia's official Best Foreign Language Film submission at the 72nd Academy Awards, but did not manage to receive a nomination.
</item 8>

<item 9>
Ivo Visković
He was a member of the Civic Alliance of Serbia (1990-1996) and of Social Democratic Union from its foundation in 1996 until the beginning of his diplomatic
career in 2001, and has been member of the European Movement in Serbia and its Forum on International Relations (he was Forum's chairman from 2006 to 2008)
</item 9>

<item 10>
Đakovo Cathedral
The Đakovo Cathedral or Cathedral basilica of St. Peter () is the cathedral of the Roman Catholic Archdiocese of Đakovo-Osijek in Đakovo, Croatia.
</item 10>

<item 11>
Milan Raspopović
Milan Raspopović received his doctoral titles in Physics and in Philosophy from University of Belgrade. His previou doctoral work was in cosmic ray physics. The
research was interrupted and then abandoned after the funding for cosmic and particle physics research, provided by the Government of Yugoslavia, came to a
halt.
</item 11>

<item 12>
Love Around
"Love Around" was filmed entirely on location in Taiwan. Asia FM 92.7, the radio station depicted in the drama is an actual free to air radio station in Taiwan
with its headquarters and broadcasting station in Taoyuan City, Taoyuan County. The building and set used in the drama to depict the radio station is actually
an office building located at 257 Xinhu 2nd Rd., Neihu District, Taipei City, which is only a few blocks from Sanlih's broadcasting headquarters in the Neihu
District of Taipei. The resort that Zhou Zhen owns is the former "Leo Ocean Resort" now called "EHR Hotels & Resorts Yilan", located in Yilan County. The homes
of both main lead characters are located in the newly developed area of Danshui District New Taipei City.
</item 12>

<item 13>
List of territorial entities where English is an official language
The following is a list of territories where English is an official language, that is, a language used in citizen interactions with government officials. In
2015, there were 54 sovereign states and 27 non-sovereign entities where English was an official language. Many country subdivisions have declared English an
official language at the local or regional level.
</item 13>

<item 14>
Olivera Marković
Olivera Marković (née Đorđević; ; 3 May 1925 – 2 July 2011) was a Serbian actress. She appeared in 170 films and television shows between 1946 and 2005. She won
the Golden Arena for Best Actress in 1964 for her role in "Službeni položaj".
</item 14>

<item 15>
Milena Reljin
Milena Reljin () (born May 25, 1967 in Belgrade, SR Serbia, Yugoslavia) is a Serbian rhythmic gymnast. She is the child of Mita Reljin, a basketball player and
coach, and Vukosava Milanović-Reljin, a basketball player for Radnički and later, Partizan. During her career Reljin won a record 9 consecutive Yugoslav Senior
National Titles, from 1981 to 1989.
</item 15>

<item 16>
Movement for Changes
In the 2006 parliamentary election, the party ran for the first time, winning 11 of 81 seats. It became a vocal opposition party and forged links with the Serb
People's Party and the Socialist People's Party of Montenegro in an attempt to unify the country's political opposition.
</item 16>

<item 17>
Josip Broz Tito
On 6 April 1941, German forces, with Hungarian and Italian assistance, launched an invasion of Yugoslavia. On 10 April 1941, Slavko Kvaternik proclaimed the
Independent State of Croatia, and Tito responded by forming a Military Committee within the Central Committee of the Yugoslav Communist Party. Attacked from all
sides, the armed forces of the Kingdom of Yugoslavia quickly crumbled. On 17 April 1941, after King Peter II and other members of the government fled the
country, the remaining representatives of the government and military met with the German officials in Belgrade. They quickly agreed to end military resistance.
On 1 May 1941, Tito issued a pamphlet calling on the people to unite in a battle against the occupation. On 27 June 1941, the Central Committee of the Communist
Party of Yugoslavia appointed Tito Commander in Chief of all project national liberation military forces. On 1 July 1941, the Comintern sent precise
instructions calling for immediate action.
</item 17>

<item 18>
Roma Party
Roma Party (, ) is a political party in Serbia. It is an ethnic minority party of Romani people in Serbia.
</item 18>

<item 19>
Slavs
The word "Slavs" was used in the national anthem of the Slovak Republic (1939–1945), Yugoslavia (1943–1992) and the Federal Republic of Yugoslavia (1992–2003),
later Serbia and Montenegro (2003–2006).
</item 19>

<item 20>
Hotel Dajti
Hotel Dajti was bought for 30 million euro by the Bank of Albania and is not currently functioning as a hotel.
</item 20>

<item 21>
Battle of the Dalmatian Channels
The Battle of the Dalmatian Channels was a three-day confrontation between three tactical groups of Yugoslav Navy ships and coastal artillery, and a detachment
of naval commandos of the Croatian Navy fought on 14–16 November 1991 during the Croatian War of Independence. On 14 November, the commandos torpedoed the
"Mirna"-class patrol boat PČ-176 "Mukos" close to the island of Brač in the Split Channel of the Adriatic Sea, prompting a Yugoslav naval bombardment of Brač
and Šolta Island the same day. The drifting "Mukos" was salvaged by Croatian civilian boats and was beached at Nečujam bay.
</item 21>

<item 22>
Portugal
Portuguese is the official language of Portugal. Portuguese is a Romance language that originated in what is now Galicia and Northern Portugal, originating from
Galician-Portuguese, which was the common language of the Galician and Portuguese people until the independence of Portugal. Particularly in the North of
Portugal, there are still many similarities between the Galician culture and the Portuguese culture. Galicia is a consultative observer of the Community of
Portuguese Language Countries. According to the Ethnologue of Languages, Portuguese and Spanish have a lexical similarity of 89% - educated speakers of each
language can communicate easily with one another.
</item 22>

<item 23>
Donje Crniljevo
Donje Crniljevo () is a village in Serbia. It is situated on the banks of the Tamnava river in the Koceljeva municipality, in the Mačva District of Central
Serbia. The village had a Serb ethnic majority and a population of 981 in 2002.
</item 23>

<item 24>
Switzerland
Switzerland has four official languages: principally German (63.5% total population share, with foreign residents, in 2013); French (22.5%) in the west; and
Italian (8.1%) in the south. The fourth official language, Romansh (0.5%), is a Romance language spoken locally in the southeastern trilingual canton of
Graubünden, and is designated by Article 4 of the Federal Constitution as a national language along with German, French, and Italian, and in Article 70 as an
official language if the authorities communicate with persons who speak Romansh. However, federal laws and other official acts do not need to be decreed in
Romansh.
</item 24>

<item 25>
Kranj railway station
Kranj railway station () is the railway station in Kranj, the third largest municipality and fourth largest city in Slovenia. The station is located on the
railway line between Ljubljana, the capital city of Slovenia, and Villach, Austria.
</item 25>

<item 26>
Banjevac
Banjevac () is a village in Serbia. It is situated in the Krupanj municipality, in the Mačva District of Central Serbia. The village had a Serb ethnic majority
and a population of 500 in 2002.
</item 26>

<item 27>
Dići
Dići is a village situated in Ljig municipality in Serbia. The medieval church dedicated to St. John is located in the village. It was the burial place of
14th-century nobleman Vlgdrag.
</item 27>

<item 28>
CBVE-FM
Although it is a semi-satellite of CBME-FM in Montreal, most of the station's operations are in Quebec City except for master control, which is based at the
Canadian Broadcasting Centre in Toronto.
</item 28>

<item 29>
Serbian language
Serbian (српски / srpski, pronounced [sr̩̂pskiː]) is the standardized variety of the Serbo-Croatian language mainly used by Serbs. It is the official language
of Serbia, co-official in the territory of Kosovo, and one of the three official languages of Bosnia and Herzegovina. In addition, it is a recognized minority
language in Montenegro, where it is spoken by the relative majority of the population, as well as in Croatia, North Macedonia, Romania, Hungary, Slovakia, and
the Czech Republic.
</item 29>

<item 30>
CJRM-FM
CJRM-FM is a Canadian radio station, broadcasting at 97.3 FM in Labrador City. It is a Francophone community radio station branded as Rafale FM. Although still
a licensed station, it has not broadcast regularly since 2015, due to a combination of technical and staffing problems.
</item 30>

<item 31>
Greece
Near the northern Greek borders there are also some Slavic–speaking groups, locally known as Slavomacedonian-speaking, most of whose members identify ethnically
as Greeks. Their dialects can be linguistically classified as forms of either Macedonian Slavic or Bulgarian. It is estimated that after the population
exchanges of 1923, Macedonia had 200,000 to 400,000 Slavic speakers. The Jewish community in Greece traditionally spoke Ladino (Judeo-Spanish), today maintained
only by a few thousand speakers. Other notable minority languages include Armenian, Georgian, and the Greco-Turkic dialect spoken by the Urums, a community of
Caucasus Greeks from the Tsalka region of central Georgia and ethnic Greeks from southeastern Ukraine who arrived in mainly Northern Greece as economic migrants
in the 1990s.
</item 31>

<item 32>
East Timor
Democratic Republic of Timor - Leste Repúblika Demokrátika Timór Lorosa'e (Tetum) República Democrática de Timor - Leste (Portuguese) Flag Coat of arms Motto:
Unidade, Acção, Progresso (Portuguese) Unidade, Asaun, Progresu (Tetum) (English: ``Unity, Action, Progress '') Anthem: Pátria (Portuguese) (English:``
Fatherland'') Capital and largest city Dili 8 ° 20 ′ S 125 ° 20 ′ E ﻿ / ﻿ 8.34 ° S 125.34 ° E ﻿ / - 8.34; 125.34 Coordinates: 8 ° 20 ′ S 125 ° 20 ′ E ﻿ / ﻿ 8.34
° S 125.34 ° E ﻿ / - 8.34; 125.
</item 32>

<item 33>
KVCK (AM)
KVCK (1450 AM) is a radio station broadcasting a classic hits format to the Wolf Point, Montana, United States, area. The station is owned by WolfTrax
Broadcasting, LLC, and features programming from ABC Radio.
</item 33>

<item 34>
Josip Broz Tito
Because of its neutrality, Yugoslavia would often be rare among Communist countries to have diplomatic relations with right-wing, anti-Communist governments.
For example, Yugoslavia was the only communist country allowed to have an embassy in Alfredo Stroessner's Paraguay. One notable exception to Yugoslavia's
neutral stance toward anti-communist countries was Chile under Pinochet; Yugoslavia was one of many countries which severed diplomatic relations with Chile
after Salvador Allende was overthrown. Yugoslavia also provided military aid and arms supplies to staunchly anti-Communist regimes such as that of Guatemala
under Kjell Eugenio Laugerud García.
</item 34>

<item 35>
NPO Radio 1
NPO Radio 1 is a public-service radio channel in the Netherlands, broadcasting mainly news and sport. It is part of the Netherlands Public Broadcasting system,
NPO. It can be compared with BBC Radio 5 Live.
</item 35>

<item 36>
Banja Monastery
Banja Monastery () is a Serbian Orthodox Monastery located near Priboj, Serbia. Monastery Banja presents Cultural Monument of Exceptional Importance in Serbia.
</item 36>

<item 37>
Josip Broz Tito
Tito was interred in a mausoleum in Belgrade, which forms part of a memorial complex in the grounds of the Museum of Yugoslav History (formerly called "Museum
25 May" and "Museum of the Revolution"). The actual mausoleum is called House of Flowers (Kuća Cveća) and numerous people visit the place as a shrine to "better
times". The museum keeps the gifts Tito received during his presidency. The collection also includes original prints of Los Caprichos by Francisco Goya, and
many others. The Government of Serbia has planned to merge it into the Museum of the History of Serbia. At the time of his death, speculation began about
whether his successors could continue to hold Yugoslavia together. Ethnic divisions and conflict grew and eventually erupted in a series of Yugoslav wars a
decade after his death.
</item 37>

<item 38>
Rđavica
Rđavica is a village in the municipality of Surdulica, Serbia. According to the 2002 census, the village has a population of 40 people. In the village of
Rđavica, there are 38 adult inhabitants, and the average age of the population is 57.6 years (56.9 for men and 58.3 for women). There are 22 households in the
settlement, and the average number of members per household is 1.82.
</item 38>

<item 39>
Languages of Brazil
Portuguese is the official language of Brazil, and is widely spoken by most of population. Brazilian Sign Language is also an official language, minority
languages include indigenous languages, and languages of more recent European and Asian immigrants. The population speaks or signs approximately 210 languages,
of which 180 are indigenous. Less than forty thousand people actually speak any one of the indigenous languages in the Brazilian territory.
</item 39>

<item 40>
Madagascar
The Malagasy language is of Malayo-Polynesian origin and is generally spoken throughout the island. The numerous dialects of Malagasy, which are generally
mutually intelligible, can be clustered under one of two subgroups: eastern Malagasy, spoken along the eastern forests and highlands including the Merina
dialect of Antananarivo, and western Malagasy, spoken across the western coastal plains. French became the official language during the colonial period, when
Madagascar came under the authority of France. In the first national Constitution of 1958, Malagasy and French were named the official languages of the Malagasy
Republic. Madagascar is a francophone country, and French is mostly spoken as a second language among the educated population and used for international
communication.No official languages were recorded in the Constitution of 1992, although Malagasy was identified as the national language. Nonetheless, many
sources still claimed that Malagasy and French were official languages, eventually leading a citizen to initiate a legal case against the state in April 2000,
on the grounds that the publication of official documents only in the French language was unconstitutional.
</item 40>

<item 41>
Cabinet of Franjo Gregurić
The Third Government of the Republic of Croatia () or The Government of National Unity (Croatian: "Vlada nacionalnog jedinstva") was the Croatian Government
cabinet led by Prime Minister Franjo Gregurić. It was announced on 17 July 1991 in response to the escalation of the Croatian War of Independence. It was the
3rd cabinet of Croatia since the first multi-party elections, and its term ended on 12 August 1992 after the first parliamentary election under the 1990
Croatian Constitution. During the term of this cabinet Croatia gained internationally diplomatic recognition and became a member of the United Nations.
</item 41>

<item 42>
And Love Has Vanished
And Love Has Vanished () is a 1961 Yugoslavian drama film directed by Aleksandar Petrović. It was entered into the 1962 Cannes Film Festival.
</item 42>

<item 43>
KTRP (AM)
KTRP (1450 AM) is a radio station licensed to serve the community of Notus, Idaho, United States. The station is owned by Centro Familiar Cristiano. KTRP is
silent .
</item 43>

<item 44>
San Marino–Serbia relations
San Marino has an embassy in Belgrade while Serbia covers San Marino from an embassy in Rome. The Ambassador of San Marino to Serbia is Ubaldo Livolsi. The
Ambassador of Serbia to Italy accredited on non-residential basis to San Marino is Sanda Rašković Ivić. Ambassador Livolsi presented his Letters of Credence on
February 2, 2005.
</item 44>

<item 45>
Vevče
Vevče (; in older sources also "Velče") is a formerly independent settlement in the eastern part of the capital Ljubljana in central Slovenia. It was part of
the traditional region of Upper Carniola and is now included with the rest of the municipality in the Central Slovenia Statistical Region.
</item 45>

<item 46>
CKRD-FM
Owned by Touch Canada Broadcasting (2006) Inc. (the general partner) and 1188011 Alberta Ltd. and Touch Canada Broadcasting Inc. (the limited partners),
carrying on business as Touch Canada Broadcasting Limited Partnership, the station received Canadian Radio-television and Telecommunications Commission on
December 8, 2009.
</item 46>

<item 47>
WKDM
WKDM 1380 is a United States ethnic brokered radio station licensed to New York City. The station is owned by Multicultural Broadcasting and airs programming in
Mandarin Chinese, 24 hours a day from Monday to Friday. On the weekends, it broadcasts in Mexican Spanish for a Mexican audience. Its transmitting facility is
located in Carlstadt, New Jersey.
</item 47>

<item 48>
WUOT
WUOT (91.9 FM) is the National Public Radio member station in Knoxville, Tennessee. Owned by the University of Tennessee, it airs a mix of news, classical music
and jazz, along with programming from NPR, American Public Media and Public Radio International. The station is also broadcast on HD radio. It primarily
features classical music programming, but carries NPR news programs daily, as well as jazz music for ninety minutes every weeknight and all evening on Fridays
and folk music Saturday evenings. Its studios are located in the Communications Building on the UT campus.
</item 48>

<item 49>
Kovilje
Kovilje is a village in the municipality of Ivanjica, Serbia. According to the 2011 census, the village has a population of 18 inhabitants. It is situated
between Mountains Golija and Javor in central Serbia.
</item 49>

<item 50>
Dialect
The classification of speech varieties as dialects or languages and their relationship to other varieties of speech can be controversial and the verdicts
inconsistent. English and Serbo-Croatian illustrate the point. English and Serbo-Croatian each have two major variants (British and American English, and
Serbian and Croatian, respectively), along with numerous other varieties. For political reasons, analyzing these varieties as "languages" or "dialects" yields
inconsistent results: British and American English, spoken by close political and military allies, are almost universally regarded as dialects of a single
language, whereas the standard languages of Serbia and Croatia, which differ from each other to a similar extent as the dialects of English, are being treated
by some linguists from the region as distinct languages, largely because the two countries oscillate from being brotherly to being bitter enemies. (The
Serbo-Croatian language article deals with this topic much more fully.)
</item 50>

<item 51>
Delta DMD
Delta DMD (), a subsidiary company of Delta Holding, is an importer and wholesaler of food and beauty products with headquarters in Belgrade, Serbia. It is also
operating in neighboring Montenegro. It was founded in 1997, and has around 340 employees.
</item 51>

<item 52>
Kiri Territory
Kiri Territory is an administrative region in the Mai-Ndombe District of Bandundu Province, Democratic Republic of the Congo. The headquarters is the town of
Kiri.
</item 52>

<item 53>
Belgrade (film)
Belgrade (also known as Belgrade with Boris Malagurski) is a 2013 Serbian documentary film directed by Boris Malagurski about Belgrade, the capital of Serbia.
The documentary film had its world premiere on 19 October 2013 at Sava Centar in Belgrade and was aired on Radio Television Serbia on 20 October 2014.
</item 53>

<item 54>
Official Languages Act (Canada)
The Official Languages Act (French: Loi sur les langues officielles) is a Canadian law that came into force on September 9, 1969, which gives French and English
equal status in the government of Canada. This makes them ``official ''languages, having preferred status in law over all other languages. Although the Official
Languages Act is not the only piece of federal language law, it is the legislative keystone of Canada's official bilingualism. It was substantially amended in
1988. Both languages are equal in Canada's government and in all the services it controls, such as the courts.
</item 54>

<item 55>
Vukpalaj
Vukpalaj (also known as Vukpalaj-Bajzë) is a settlement in the former Kastrat Municipality, Shkodër County, northern Albania. At the 2015 local government
reform it became part of the municipality Malësi e Madhe. It has a population of 768.
</item 55>

<item 56>
Jabukovac, Negotin
Jabukovac (, , derived from "Jabuka" - apple) is a village in Serbia. It is located in the municipality of Negotin, in the Bor District, near the borders
between Serbia, Romania and Bulgaria.
</item 56>

<item 57>
Le Soir
Le Soir (, "The Evening") is a French-language daily Belgian newspaper. Founded in 1887 by Emile Rossel, it was intended as a politically-independent and
traditionally Liberal source of news. It is one of the most popular Francophone newspapers in Belgium, competing with "La Libre Belgique", and since 2005 has
appeared in Berliner format. It is owned by Rossel & Cie, which also owns several Belgian news outlets and the French paper "La Voix du Nord".
</item 57>

<item 58>
Operation Storm
The HV was supported by the Croatian special police advancing from the Velebit Mountain, and the ARBiH located in the Bihać pocket, in the Army of the Republic
of Serb Krajina's (ARSK) rear. The battle, launched to restore Croatian control of of territory, representing 18.4% of the territory it claimed, and Bosnian
control of Western Bosnia, was the largest European land battle since the Second World War. Operation Storm commenced at dawn on 4 August 1995 and was declared
complete on the evening of 7 August, despite significant mopping-up operations against pockets of resistance lasting until 14 August.
</item 58>

<item 59>
Yugoslavia at the Olympics
Federal Republic of Yugoslavia, formed as a joint state by only Montenegro and Serbia after the breakup of Yugoslavia, from 1992–2002 (due to UN ban allowed to
compete as Independent Olympic Participants at the 1992 Summer Olympics and was not allowed to compete at 1994 Winter Olympics)Two of the successor nations
(Croatia and Slovenia) began to compete as independent teams at the Olympics starting at the 1992 Winter Games and Bosnia and Herzegovina at the 1992 Summer
Games and as of the 2008 Summer Olympics, all six successor nations, former socialist republics, have participated independently. Kosovo, a former autonomous
province, made its Olympic debut as an independent national team at the 2016 Summer Olympics.
</item 59>

<item 60>
Brinovščica
Brinovščica (; in older sources also "Brinošica", ) is a small settlement in the hills north of Sodražica in southern Slovenia. It lies in the Municipality of
Ribnica, part of the traditional region of Lower Carniola, and is now included in the Southeast Slovenia Statistical Region.
</item 60>

<item 61>
Josip Broz Tito
On 7 April 1963, the country changed its official name to the Socialist Federal Republic of Yugoslavia. Reforms encouraged private enterprise and greatly
relaxed restrictions on freedom of speech and religious expression. Tito subsequently went on a tour of the Americas. In Chile, two government ministers
resigned over his visit to that country. In the autumn of 1960 Tito met President Dwight D. Eisenhower at the United Nations General Assembly meeting. Tito and
Eisenhower discussed a range of issues from arms control to economic development. When Eisenhower remarked that Yugoslavia's neutralism was "neutral on his
side", Tito replied that neutralism did not imply passivity but meant "not taking sides".
</item 61>

<item 62>
Ivan Levaï
Ivan Levaï (born 18 March 1937 in Budapest) is a journalist in France. He has occupied many positions in radio, television and press journalism. For several
years he presented the review of the press in the morning news show on France Inter radio. As of 2011 he presents a press review on France Inter on Saturday and
Sunday mornings.
</item 62>

<item 63>
Music of the Old Serbia
Music of the Old Serbia is a debut vinyl album by Ensemble Renaissance, released in 1983 on the PGP RTB label (also released as an audio cassette). It is also
Ensemble's first album with early music of Serbia. They will revisit the theme of Serbian Medieval songs and dances on the Roots of the Balkan, and some of the
material from this album will be remastered on the Music of Old Serbia - Chants from 14th to the 18th century dedicated exclusively to the Medieval Serbian
chant.
</item 63>

<item 64>
Tilva Roš
Tilva Roš is a 2010 Serbian coming of age drama following a group of skaters from Bor, a small mining town in eastern part of Serbia, during their first summer
after finishing high school.
</item 64>

<item 65>
City Municipality of Velenje
The City Municipality of Velenje (; ) is one of eleven city municipalities of Slovenia. It lies in eastern Slovenia and was established in 1994. Its centre is
the town of Velenje. The area traditionally belongs to the region of Styria and has been since 1995 included in Savinja Statistical Region.
</item 65>

<item 66>
List of territorial entities where German is an official language
370 32,075 (85.8%) 5,200 (13.9%) De jure sole nationwide official language Total 109,787,669 87,875,432 9,368,946 Total speakers: 97,244,378
</item 66>

<item 67>
Guyana
Guyana is the only South American nation in which English is the official language. The majority of the population, however, speak Guyanese Creole, an English -
based creole language, as a first language. Guyana is part of the Anglophone Caribbean. CARICOM, of which Guyana is a member, is headquartered in Guyana's
capital and largest city, Georgetown. In 2008, the country joined the Union of South American Nations as a founding member.
</item 67>

<item 68>
Ciril Cvetko
Cvetko was born in Vučja Vas near Ljutomer in northeastern Slovenia in 1920. He studied music at the Ljubljana Academy of Music and graduated in 1948. He also
completed graduate studies in Prague and Paris. He worked at Triglav Film, the Slovene National Theatre Opera and Ballet Company, and the Slovenian Philharmonic
Orchestra. He died in Ljubljana in 1999.
</item 68>

<item 69>
Greece
During the 19th and 20th centuries there was a major dispute known as the Greek language question, on whether the official language of Greece should be the
archaic Katharevousa, created in the 19th century and used as the state and scholarly language, or the Dimotiki, the form of the Greek language which evolved
naturally from Byzantine Greek and was the language of the people. The dispute was finally resolved in 1976, when Dimotiki was made the only official variation
of the Greek language, and Katharevousa fell to disuse.
</item 69>

<item 70>
WOLR
WOLR (91.3 FM) is a Christian contemporary music formatted radio station licensed to serve the community of Lake City, Florida, United States. The station's
broadcast license is held by Faith Radio Network, Inc.
</item 70>

<item 71>
Baljev Dol
Baljev Dol is a village in the municipality of Dimitrovgrad, Serbia. According to the 2002 census, the village has a population of 8 people. The village was
larger until the unrest in the area following the dissolution of Yugoslavia forced many relations of big-serving tennis ace Ivo Karlović to flee the area.
</item 71>

<item 72>
Marko Jevtović
Marko Jevtović (, born 5 January 1987 in Belgrade, SR Serbia, Yugoslavia) is a Serbian table tennis player. At the 2009 Summer Universiade, he won a bronze
medal in the Men's doubles. He competed at the 2012 Summer Olympics in the Men's singles, but was defeated in the first round.
</item 72>

<item 73>
Crnče (Bela Palanka)
Crnče is a village in the municipality of Bela Palanka, Serbia. According to the 2002 census, the village has a population of 64 people. The village has a
slight connection with big-serving tennis ace Ivo Karlović as his father came from a nearby farm. Ivo has often returned to the area however since a
confrontation with local police over an alleged incident of exposure he has ceased such visits until such time as he receives an official apology and retraction
of the allegation.
</item 73>

<item 74>
Miami
Miami is a major television production center, and the most important city in the U.S. for Spanish language media. Univisión, Telemundo and UniMÁS have their
headquarters in Miami, along with their production studios. The Telemundo Television Studios produces much of the original programming for Telemundo, such as
their telenovelas and talk shows. In 2011, 85% of Telemundo's original programming was filmed in Miami. Miami is also a major music recording center, with the
Sony Music Latin and Universal Music Latin Entertainment headquarters in the city, along with many other smaller record labels. The city also attracts many
artists for music video and film shootings.
</item 74>

<item 75>
Rita Marko
Rita Marko (17 February 1920 – 15 June 2018) was an Albanian political figure who served in a number of positions in Albania during its socialist period.
</item 75>

<item 76>
Battle of Mojkovac
The Battle of Mojkovac was a World War I battle fought between 6 January and 7 January 1916 near Mojkovac, Montenegro, between the armies of Austria-Hungary and
Montenegro. It ended with a Montenegrin Pyrrhic victory.
</item 76>

<item 77>
Cyprus
Cyprus has two official languages, Greek and Turkish. Armenian and Cypriot Maronite Arabic are recognised as minority languages. Although without official
status, English is widely spoken and it features widely on road signs, public notices, and in advertisements, etc. English was the sole official language during
British colonial rule and the lingua franca until 1960, and continued to be used (de facto) in courts of law until 1989 and in legislation until 1996. 80.4% of
Cypriots are proficient in the English language as a second language. Russian is widely spoken among the country's minorities, residents and citizens of
post-Soviet countries, and Pontic Greeks. Russian, after English and Greek, is the third language used on many signs of shops and restaurants, particularly in
Limassol and Paphos. In addition to these languages, 12% speak French and 5% speak German.
</item 77>

<item 78>
Czech language
Czech, the official language of the Czech Republic (a member of the European Union since 2004), is one of the EU's official languages and the 2012 Eurobarometer
survey found that Czech was the foreign language most often used in Slovakia. Economist Jonathan van Parys collected data on language knowledge in Europe for
the 2012 European Day of Languages. The five countries with the greatest use of Czech were the Czech Republic (98.77 percent), Slovakia (24.86 percent),
Portugal (1.93 percent), Poland (0.98 percent) and Germany (0.47 percent).
</item 78>

<item 79>
Communications in Somalia
There are a number of radio news agencies based in Somalia. Established during the colonial period, Radio Mogadishu initially broadcast news items in both
Somali and Italian. The station was modernized with Russian assistance following independence in 1960, and began offering home service in Somali, Amharic and
Oromo. After closing down operations in the early 1990s due to the civil war, the station was officially re-opened in the early 2000s by the Transitional
National Government. In the late 2000s, Radio Mogadishu also launched a complementary website of the same name, with news items in Somali, Arabic and English.
</item 79>

<item 80>
Madagascar
The High Constitutional Court observed in its decision that, in the absence of a language law, French still had the character of an official language.In the
Constitution of 2007, Malagasy remained the national language while official languages were reintroduced: Malagasy, French, and English. English was removed as
an official language from the constitution approved by voters in the November 2010 referendum. The outcome of the referendum, and its consequences for official
and national language policy, are not recognized by the political opposition, who cite lack of transparency and inclusiveness in the way the election was
organized by the High Transitional Authority.
</item 80>

<item 81>
Catalan language
Catalan (/ˈkætəlæn/; autonym: català [kətəˈla] or [kataˈla]) is a Romance language named for its origins in Catalonia, in what is northeastern Spain and
adjoining parts of France. It is the national and only official language of Andorra, and a co-official language of the Spanish autonomous communities of
Catalonia, the Balearic Islands, and Valencia (where the language is known as Valencian, and there exist regional standards). It also has semi-official status
in the city of Alghero on the Italian island of Sardinia. It is also spoken with no official recognition in parts of the Spanish autonomous communities of
Aragon (La Franja) and Murcia (Carche), and in the historic French region of Roussillon/Northern Catalonia, roughly equivalent to the department of
Pyrénées-Orientales.
</item 81>

<item 82>
Mali
Mali's official language is French and over 40 African languages also are spoken by the various ethnic groups. About 80% of Mali's population can communicate in
Bambara, which serves as an important lingua franca.Mali has 12 national languages beside French and Bambara, namely Bomu, Tieyaxo Bozo, Toro So Dogon, Maasina
Fulfulde, Hassaniya Arabic, Mamara Senoufo, Kita Maninkakan, Soninke, Koyraboro Senni, Syenara Senoufo, Tamasheq and Xaasongaxango. Each is spoken as a first
language primarily by the ethnic group with which it is associated.
</item 82>

<item 83>
Media in Pristina
Media in Pristina have followed all elections held in Kosova, especially a great impact was noted in Kosova local elections, 2013,where media dedicated most of
their time in political debates,advertisements and political parties programs.
</item 83>

<item 84>
Josip Broz Tito
In 1934 the Zagreb Provincial Committee sent Tito to Vienna where all the Central Committee of the Communist Party of Yugoslavia had sought refuge. He was
appointed to the Committee and started to appoint allies to him, among them Edvard Kardelj, Milovan Đilas, Aleksandar Ranković and Boris Kidrič. In 1935, Tito
travelled to the Soviet Union, working for a year in the Balkans section of Comintern. He was a member of the Soviet Communist Party and the Soviet secret
police (NKVD). Tito was also involved in recruiting for the Dimitrov Battalion, a group of volunteers serving in the Spanish Civil War. In 1936, the Comintern
sent "Comrade Walter" (i.e. Tito) back to Yugoslavia to purge the Communist Party there. In 1937, Stalin had the Secretary-General of the CPY, Milan Gorkić,
murdered in Moscow. Subsequently Tito was appointed Secretary-General of the still-outlawed CPY.
</item 84>

<item 85>
Communications in Somalia
The Somali Postal Service (Somali Post) is the national postal service of the Federal Government of Somalia. It is part of the Ministry of Information, Posts
and Telecommunication.
</item 85>

<item 86>
Aleksandar Petrović (film director)
Aleksandar "Saša" Petrović (14 January 1929 – 20 August 1994) was a French-born acclaimed Serbian and Yugoslav film director who was one of the leading European
directors in the 1960s and one of the major figures of the Yugoslav Black Wave. Two of his films were nominated for the Academy Award for Best Foreign Language
Film: "Three" in 1966 and "I Even Met Happy Gypsies" ("Feather Gatherers") in 1967. The latter (original title "Skupljaci perja") was the first movie that
presented the existence of Gypsies in society and everyday life; it was also the first full-feature film where Gypsies spoke their own language, Roma. Most
roles were interpreted by real Gypsies; this was their movie. "As a child, I observed them and saw in these people faith and irrationality," said Petrović "I
Even Met Happy Gypsies" won the FIPRESCI Prize and the Grand Prize of the Jury at the Cannes Film Festival; it also received a nomination for a Golden Globe.
</item 86>

<item 87>
Serbo-Croatian
Like most Slavic languages, there are mostly three genders for nouns: masculine, feminine, and neuter, a distinction which is still present even in the plural
(unlike Russian and, in part, the Čakavian dialect). They also have two numbers: singular and plural. However, some consider there to be three numbers (paucal
or dual, too), since (still preserved in closely related Slovene) after two (dva, dvije/dve), three (tri) and four (četiri), and all numbers ending in them
(e.g. twenty-two, ninety-three, one hundred four) the genitive singular is used, and after all other numbers five (pet) and up, the genitive plural is used.
(The number one [jedan] is treated as an adjective.) Adjectives are placed in front of the noun they modify and must agree in both case and number with it.
</item 87>

<item 88>
Boris Tadić
Boris Tadić (, ; born 15 January 1958) is a Serbian politician who served as President of Serbia from 2004 to 2012. He was elected to his first term on 27 June
2004, when Serbia was part of Serbia and Montenegro, and re-elected for a second term on 3 February 2008, this time as president of independent Serbia. He
resigned on 5 April 2012 in order to trigger an early election. Prior to his presidency, Tadić served as the last Minister of Telecommunications of the Federal
Republic of Yugoslavia and as the first Minister of Defence of Serbia and Montenegro. He is a psychologist by profession.
</item 88>

<item 89>
CJBC-FM
CJBC-FM is a public Canadian radio station, broadcasting at 90.3 MHz in Toronto, Ontario. A French-language station, it airs the programming of Radio-Canada's
Ici Musique network. CJBC's studios are located in the Canadian Broadcasting Centre, while its transmitter is located atop First Canadian Place in Toronto's
Financial District.
</item 89>

<item 90>
List of territorial entities where German is an official language
Country Population 2014 / 2015 Speakers Notes (native) (second) Germany 81,083,600 74,430,000 (91.8%) 5,600,000 (6.9%) Sole nationwide official language Belgium
11,245,629 73,000 (0.6%) 2,472,746 (22%) De jure nationwide co-official language (majority language only in German speaking community) Austria 8,602,112
7,999,964 (93%) 516,000 (6%) De jure sole nationwide official language Switzerland 8,256,000 5,329,393 (64.6%) 395,000 (5%) Co-official language at federal
level; de jure sole official language in 17, co-official in 4 cantons (out of 26) Luxembourg 562,958 11,000 (2%) 380,000 (67.5%) De jure nationwide co-official
language Liechtenstein 37,370 32,075 (85.8%) 5,200 (13.
</item 90>

<item 91>
Dimitar Andonovski
Dimitar Andonovski was a student for the Center for Music Education in his native home town of Bitola, Republic of Macedonia. He is not known only for being
such a good singer, but he is also a good violinist. His first singing experience was in 1994 when he participated on children festival Si-Do in Bitola, and
immediately after that, he appeared on Macedonian Television.
</item 91>

<item 92>
Josip Broz Tito
Every year a "Brotherhood and Unity" relay race is organized in Montenegro, Macedonia and Serbia which ends at the "House of Flowers" in Belgrade on May 25 –
the final resting place of Tito. At the same time, runners in Slovenia, Croatia and Bosnia and Herzegovina set off for Kumrovec, Tito's birthplace in northern
Croatia. The relay is a left-over from Yugoslav times, when young people made a similar yearly trek on foot through Yugoslavia that ended in Belgrade with a
massive celebration.
</item 92>

<item 93>
Communications in Somalia
The Mogadishu-based Somali National Television is the principal national public service broadcaster. On March 18, 2011, the Ministry of Information of the
Transitional Federal Government began experimental broadcasts of the new TV channel. After a 20-year hiatus, the station was shortly thereafter officially
re-launched on April 4, 2011. SNTV broadcasts 24 hours a day, and can be viewed both within Somalia and abroad via terrestrial and satellite platforms.
</item 93>

<item 94>
Guinea-Bissau
Only 14% of the population speaks Portuguese, established as the official language in the colonial period. Almost half the population (44%) speaks Crioulo, a
Portuguese-based creole language, and the remainder speak a variety of native African languages. The main religions are African traditional religions and Islam;
there is a Christian (mostly Roman Catholic) minority. The country's per-capita gross domestic product is one of the lowest in the world.
</item 94>

<item 95>
Bojana Stamenov
Bojana Stamenov (; born 24 June 1986) is a Serbian singer and musician best known for performing soul, jazz and R&B music, who represented Serbia, placing 9th
in the Eurovision Song Contest 2015 with the song "Beauty Never Lies". She also participates in performances for children in the Boško Buha Theatre in Belgrade.
Stamenov had her first concert on 13 June, in Sava Centar in Belgrade, while working on her debut album. The singer has announced that all the records will be
in English.
</item 95>

<item 96>
Vladimir Karalić
Vladimir Karalić (, born 22 March 1984 in Belgrade) is a Bosnian-Herzegovinian professional footballer who currently plays for First League of the Republika
Srpska club Sloboda Mrkonjić Grad as a forward.
</item 96>

<item 97>
Stadion Grbavica
Grbavica Stadium is located in Grbavica, Sarajevo, Bosnia and Herzegovina. The football stadium has terraces close to the pitch and it is the home stadium of FK
Željezničar Sarajevo and one of two stadiums of the national football team of Bosnia and Herzegovina. The stadium has a capacity to hold 13,785 seated
spectators, with more room for standing spectators under South stands (capacity up to 16,000). Grbavica Stadium is also known as "Dolina ćupova" (en. Plain of
Jars).
</item 97>

<item 98>
Andrićev Venac
Andrićev Venac (; ) is a street and the surrounding urban neighborhood of Belgrade, the capital of Serbia. It is located in Belgrade's municipality of Stari
Grad. As the official seat of the President of Serbia is located in it, it became synonymous for the politics of the president.
</item 98>

<item 99>
Donja Borina
Donja Borina () is a village in Serbia. It is situated in the Mali Zvornik municipality, in the Mačva District of Central Serbia. The village has a Serb ethnic
majority and its population was 1,731 in 2002.
</item 99>

<item 100>
Southern Europe
There are other language groupings in Southern Europe. Albanian is spoken in Albania, Kosovo, Macedoonia, and parts of Greece. Maltese is a Semitic language
that is the official language of Malta. The Basque language is spoken in the Basque Country, a region in northern Spain and southwestern France.
</item 100>
=== END ITEM id=cedd3f7accfc909d ===
