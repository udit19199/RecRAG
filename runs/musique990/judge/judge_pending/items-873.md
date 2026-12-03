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

=== ITEM id=85fb096594e9d46a ===
Gold sentences and facts:
Sentence 0: Cathay Pacific Flight 780 was a flight from Surabaya Juanda International Airport in Indonesia to Hong Kong International Airport on 13 April 2010. There were 309 passengers and a crew of 13 on board. As Flight 780 neared Hong Kong the crew were unable to change the thrust output of the engines. The aircraft, an Airbus A330-342, landed at almost twice the speed of a normal landing, suffering minor damage. The 57 passengers who sustained injuries were hurt in the ensuing slide evacuation; one of them received serious injuries.
  Fact 0.0: Cathay Pacific Flight 780 was a flight from Surabaya Juanda International Airport in Indonesia to Hong Kong International Airport on 13 April 2010.
  Fact 0.1: There were 309 passengers and a crew of 13 on board Cathay Pacific Flight 780.
  Fact 0.2: As Flight 780 neared Hong Kong, the crew were unable to change the thrust output of the engines.
  Fact 0.3: The aircraft, an Airbus A330-342, landed at almost twice the speed of a normal landing.
  Fact 0.4: The aircraft suffered minor damage when it landed.
  Fact 0.5: The 57 passengers who sustained injuries were hurt in the ensuing slide evacuation.
  Fact 0.6: One of the injured passengers received serious injuries.
Sentence 1: Democratic Republic of Timor - Leste Repúblika Demokrátika Timór Lorosa'e (Tetum) República Democrática de Timor - Leste (Portuguese) Flag Coat of arms Motto: Unidade, Acção, Progresso (Portuguese) Unidade, Asaun, Progresu (Tetum) (English: ``Unity, Action, Progress '') Anthem: Pátria (Portuguese) (English:`` Fatherland'') Capital and largest city Dili 8 ° 20 ′ S 125 ° 20 ′ E ﻿ / ﻿ 8.34 ° S 125.34 ° E ﻿ / - 8.34; 125.34 Coordinates: 8 ° 20 ′ S 125 ° 20 ′ E ﻿ / ﻿ 8.34 ° S 125.34 ° E ﻿ / - 8.34; 125.34 Official languages Tetum Portuguese National languages 15 languages (show) Atauru Baikeno Bekais Bunak Fataluku Galoli Habun Idalaka Kawaimina Kemak Makalero Makasae Makuva Mambai Tokodede Religion (2010) 96.9% Roman Catholic 3.1% other religions Demonym East Timorese Timorese Maubere (informal) Government Unitary semi-presidential constitutional republic President Francisco Guterres Prime Minister Mari Alkatiri Legislature National Parliament Formation Portuguese Timor 16th century Independence declared 28 November 1975 Annexation by Indonesia 17 July 1976 Administered by UNTAET 25 October 1999 Independence restored 20 May 2002 Area Total 15,410 km (5,950 sq mi) (154th) Water (%) negligible Population 2015 census 1,167,242 Density 78 / km (202.0 / sq mi) GDP (PPP) 2017 estimate Total $4.567 billion Per capita $5,479 (148th) GDP (nominal) 2014 estimate Total $2.498 billion Per capita $3,330 HDI (2015) 0.605 medium 133rd Currency United States Dollar (USD) Time zone (UTC + 9) Drives on the left Calling code + 670 ISO 3166 code TL Internet TLD. tl Website timor-leste.gov.tl Fifteen further ``national languages ''are recognised by the Constitution. Centavo coins also used.. tp has been phased out.
  Fact 1.0: The official name of Timor-Leste is Democratic Republic of Timor - Leste.
  Fact 1.1: The name in Tetum is Repúblika Demokrátika Timór Lorosa'e, and in Portuguese is República Democrática de Timor - Leste.
  Fact 1.2: Timor-Leste's motto is Unidade, Acção, Progresso (Portuguese), Unidade, Asaun, Progresu (Tetum), meaning "Unity, Action, Progress" in English.
  Fact 1.3: Timor-Leste's anthem is Pátria (Portuguese), meaning "Fatherland" in English.
  Fact 1.4: The capital and largest city of Timor-Leste is Dili.
  Fact 1.5: Dili is located at coordinates 8° 20′ S 125° 20′ E (8.34° S 125.34° E).
  Fact 1.6: The official languages of Timor-Leste are Tetum and Portuguese.
  Fact 1.7: Timor-Leste has 15 national languages: Atauru, Baikeno, Bekais, Bunak, Fataluku, Galoli, Habun, Idalaka, Kawaimina, Kemak, Makalero, Makasae, Makuva, Mambai and Tokodede.
  Fact 1.8: In 2010, 96.9% of Timor-Leste's population was Roman Catholic.
  Fact 1.9: In 2010, 3.1% of Timor-Leste's population followed other religions.
  Fact 1.10: The demonyms of Timor-Leste are East Timorese and Timorese, and informally Maubere.
  Fact 1.11: Timor-Leste is a unitary semi-presidential constitutional republic.
  Fact 1.12: The president of Timor-Leste is Francisco Guterres.
  Fact 1.13: The prime minister of Timor-Leste is Mari Alkatiri.
  Fact 1.14: The legislature of Timor-Leste is the National Parliament.
  Fact 1.15: Timor-Leste was formed as Portuguese Timor in the 16th century.
  Fact 1.16: Timor-Leste declared independence on 28 November 1975.
  Fact 1.17: Indonesia annexed Timor-Leste on 17 July 1976.
  Fact 1.18: Timor-Leste was administered by UNTAET from 25 October 1999.
  Fact 1.19: Timor-Leste's independence was restored on 20 May 2002.
  Fact 1.20: Timor-Leste's total area is 15,410 km² (5,950 sq mi), ranked 154th; its water area is negligible.
  Fact 1.21: Timor-Leste's population in the 2015 census was 1,167,242.
  Fact 1.22: Timor-Leste's population density is 78 per km² (202.0 per sq mi).
  Fact 1.23: Timor-Leste's GDP (PPP) 2017 estimate total is $4.567 billion.
  Fact 1.24: Timor-Leste's GDP (PPP) 2017 estimate per capita is $5,479, ranked 148th.
  Fact 1.25: Timor-Leste's GDP (nominal) 2014 estimate total is $2.498 billion.
  Fact 1.26: Timor-Leste's GDP (nominal) 2014 estimate per capita is $3,330.
  Fact 1.27: Timor-Leste's HDI in 2015 was 0.605, medium, ranked 133rd.
  Fact 1.28: The currency of Timor-Leste is the United States Dollar (USD).
  Fact 1.29: Timor-Leste's time zone is UTC + 9.
  Fact 1.30: Timor-Leste drives on the left.
  Fact 1.31: Timor-Leste's calling code is +670.
  Fact 1.32: Timor-Leste's ISO 3166 code is TL.
  Fact 1.33: Timor-Leste's internet TLD is .tl.
  Fact 1.34: Timor-Leste's website is timor-leste.gov.tl.
  Fact 1.35: Fifteen further "national languages" are recognised by the Constitution of Timor-Leste.
  Fact 1.36: Centavo coins are also used in Timor-Leste.
  Fact 1.37: The tp internet TLD has been phased out.
Sentence 2: BULLET::::- On 4 March 2006, Lion Air Flight 8987, a McDonnell Douglas MD-82, crashed after landing at Juanda International Airport. Reverse thrust was used during landing, although the left thrust reverser was stated to be out of service. This caused the aircraft to veer to the right and skid off the runway, coming to rest about from the approach end of the runway. There were no fatalities, but the aircraft was badly damaged and later written off.
  Fact 2.0: On 4 March 2006, Lion Air Flight 8987, a McDonnell Douglas MD-82, crashed after landing at Juanda International Airport.
  Fact 2.1: Reverse thrust was used during the landing of Lion Air Flight 8987, although the left thrust reverser was stated to be out of service.
  Fact 2.2: The aircraft veered to the right and skidded off the runway, coming to rest about from the approach end of the runway.
  Fact 2.3: There were no fatalities in the Lion Air Flight 8987 crash.
  Fact 2.4: The aircraft in the Lion Air Flight 8987 crash was badly damaged and later written off.
Sentence 3: The Indonesia–Timor Leste Commission on Truth and Friendship was a truth commission established jointly by the governments of Indonesia and East Timor in August 2005. The commission was officially created to investigate acts of violence that occurred around the independence referendum held in East Timor in 1999 and sought to find the "conclusive truth" behind the events. After holding private hearings and document reviews, the commission handed in the final report on July 15, 2008 to the presidents of both nations, and was fully endorsed by Indonesian President Susilo Bambang Yudhoyono, providing the first acknowledgement by the government of Indonesia of the human rights violations committed by state institutions in Timor. The commission is notable for being the first modern truth commission to be bilateral.
  Fact 3.0: The Indonesia–Timor Leste Commission on Truth and Friendship was a truth commission established jointly by the governments of Indonesia and East Timor in August 2005.
  Fact 3.1: The commission was officially created to investigate acts of violence that occurred around the 1999 independence referendum in East Timor.
  Fact 3.2: The commission sought to find the "conclusive truth" behind the events.
  Fact 3.3: After holding private hearings and document reviews, the commission handed in its final report on July 15, 2008.
  Fact 3.4: The commission handed its final report to the presidents of both nations.
  Fact 3.5: The final report was fully endorsed by Indonesian President Susilo Bambang Yudhoyono.
  Fact 3.6: The report provided the first acknowledgement by the government of Indonesia of the human rights violations committed by state institutions in Timor.
  Fact 3.7: The commission is notable for being the first modern truth commission to be bilateral.

Retrieved items:
<item 1>
UDRA
UDRA (União Desportiva Rei Amador) is a football club that plays in the São Tomé and Príncipe Championship. The team is based in the southern part of the island
of São Tomé in the city of São João dos Angolares and plays at Campo de Ribeira Peixe nearby. The club is named after Rei Amador, a slave king in Angolares
mythology.
</item 1>

<item 2>
President of Sierra Leone
As the head of the executive branch of the Sierra Leone government, the president implements laws passed by parliament. The president has influence, especially
over members of the party of the President in the legislative branch of Parliament. The president constitutionally appoints judges of the Sierra Leone Judicial
branch, including judges of the high court, the court of appeals and the Supreme Court. The president heads a Cabinet of ministers, which must be approved by
the Parliament. The president is the most famous, the most powerful, and the most influential person in the Government of Sierra Leone. The President of Sierra
Leone is addressed as His Excellency. The current President of Sierra Leone is Rt. Brigadier Julius Maada Bio.
</item 2>

<item 3>
Marshall Islands International Airport
Marshall Islands International Airport , also known as Amata Kabua International Airport, is located in the western part of Rairok on the south side of Majuro
Atoll, the capital of the Republic of the Marshall Islands. The airport was built during World War II (1943) on Anenelibw and Lokojbar islets. It replaced
Majuro Airfield, a coral-surfaced airstrip at Delap Island near the eastern end of Majuro Atoll that had been originally constructed by Japanese occupation
forces in 1942.
</item 3>

<item 4>
Treaty
The Brazilian federal constitution states that the power to enter into treaties is vested in the president and that such treaties must be approved by Congress
(articles 84, clause VIII, and 49, clause I). In practice, this has been interpreted as meaning that the executive branch is free to negotiate and sign a
treaty, but its ratification by the president is contingent upon the prior approval of Congress. Additionally, the Federal Supreme Court has ruled that,
following ratification and entry into force, a treaty must be incorporated into domestic law by means of a presidential decree published in the federal register
in order to be valid in Brazil and applicable by the Brazilian authorities.
</item 4>

<item 5>
Kenya
Kenya is a presidential representative democratic republic. The president is both the head of state and head of government, and of a multi-party system.
Executive power is exercised by the government. Legislative power is vested in both the government and the National Assembly and the Senate. The Judiciary is
independent of the executive and the legislature. There was growing concern especially during former president Daniel arap Moi's tenure that the executive was
increasingly meddling with the affairs of the judiciary.Kenya has a high degree of corruption according to Transparency International's Corruption Perception
Index (CPI), a metric which attempts to gauge the prevalence of public sector corruption in various countries. In 2012, the nation placed 139th out of 176 total
countries in the CPI, with a score of 27/100. However, there are several rather significant developments with regards to curbing corruption from the Kenyan
government, for instance, the establishment of a new and independent Ethics and Anti-Corruption Commission (EACC).
</item 5>

<item 6>
Norfolk Island
Norfolk Island is the only non-mainland Australian territory to have achieved self-governance. The Norfolk Island Act 1979, passed by the Parliament of
Australia in 1979, is the Act under which the island was governed until the passing of the Norfolk Island Legislation Amendment Act 2015. The Australian
government maintains authority on the island through an Administrator, currently Gary Hardgrave. From 1979 to 2015, a Legislative Assembly was elected by
popular vote for terms of not more than three years, although legislation passed by the Australian Parliament could extend its laws to the territory at will,
including the power to override any laws made by the assembly.
</item 6>

<item 7>
Johan Ferrier
Johan Henri Eliza Ferrier (12 May 1910 – 4 January 2010) was a Surinamese politician who served as the 1st President of Suriname from 25 November 1975 to 13
August 1980. He was that country's last governor before independence, from 1968 to 1975, and first president after it gained independence from the Netherlands.
</item 7>

<item 8>
Togo
Togo (), officially the Togolese Republic (), is a country in West Africa bordered by Ghana to the west, Benin to the east and Burkina Faso to the north. The
sovereign state extends south to the Gulf of Guinea, where its capital Lomé is located. Togo covers , making it one of the smallest countries in Africa, with a
population of approximately /1e6 round 1 million.
</item 8>

<item 9>
Australia
In 2015, the Commonwealth Parliament abolished self-government, integrating Norfolk Island into the Australian tax and welfare systems and replacing its
legislative assembly with a council. Macquarie Island is administered by Tasmania, and Lord Howe Island by New South Wales.
</item 9>

<item 10>
Milingimbi Airport
Milingimbi Airport is an airport located east northeast of Milingimbi on Milingimbi Island, Northern Territory in Australia. The airport received funding for
security upgrades in 2006.
</item 10>

<item 11>
Barthélemy Boganda
Barthélemy Boganda (4 April 1910 – 29 March 1959) was the leading nationalist politician of what is now the Central African Republic. Boganda was active prior
to his country's independence, during the period when the area, part of French Equatorial Africa, was administered by France under the name of Oubangui-Chari.
He served as the first Prime Minister of the Central African Republic autonomous territory.
</item 11>

<item 12>
Madagascar
The High Constitutional Court observed in its decision that, in the absence of a language law, French still had the character of an official language.In the
Constitution of 2007, Malagasy remained the national language while official languages were reintroduced: Malagasy, French, and English. English was removed as
an official language from the constitution approved by voters in the November 2010 referendum. The outcome of the referendum, and its consequences for official
and national language policy, are not recognized by the political opposition, who cite lack of transparency and inclusiveness in the way the election was
organized by the High Transitional Authority.
</item 12>

<item 13>
Zeferino Martins
Zeferino Martins, also known as Ze Martins (born September 5, 1985) is an East Timorese footballer who plays as midfielder for Ad. Dili Oeste and the
Timor-Leste national team.
</item 13>

<item 14>
Tinson Pen Aerodrome
Tinson Pen Aerodrome in Kingston, Jamaica is the largest of Jamaica's three domestic airports. It is located on Marcus Garvey Drive, a major highway that links
Kingston to the nearby residential community of Portmore. The airport is also located near the Kingston Free Zone, a transshipment port. The airport caters
mainly to business travellers. The airport also provides a vital commercial link between the cities of Kingston and Montego Bay.
</item 14>

<item 15>
Vangjush Dako
Vangjush Dako is the current mayor of the city of Durrës, Albania. He was elected to the post following the February 2007 local elections. He is a member of the
Socialist Party of Albania.
</item 15>

<item 16>
Sino-Indonesian Dual Nationality Treaty
The Sino-Indonesian Dual Nationality Treaty was a bilateral agreement between the People's Republic of China and the Republic of Indonesia that forced Chinese
Indonesians with dual nationality of both countries to choose citizenship of just one. It was signed by Zhou Enlai, Premier and Foreign Minister of China, and
Sunario, Foreign Minister of Indonesia, on 22 April 1955 during the Asian–African Conference in Bandung. Following ratification by both parties, the treaty came
into force on 20 January 1960 after an exchange of the instruments of ratification in Beijing.
</item 16>

<item 17>
Air Defense Identification Zone (East China Sea)
The East China Sea Air Defense Identification Zone (abbreviated ADIZ) is an Air Defense Identification Zone covering most of the East China Sea where the
People's Republic of China announced that it was introducing new air traffic restrictions in November 2013. The area consists of the airspace from about, and
including, the Japanese controlled Senkaku Islands (which are known as the Diaoyu Islands in mainland China and are claimed by mainland China as well as Taiwan)
north to South Korean-claimed Socotra Rock (known as Suyan Jiao in China). About half of the area overlaps with a Japanese ADIZ, while also overlapping to a
small extent with the South Korean and Taiwanese ADIZ. When introduced the Chinese initiative was controversial as requirements were imposed that other
countries with air defense identification zones do not impose and it included contested maritime areas. Critics said the move escalated the Senkaku Islands
dispute between China and Japan.
</item 17>

<item 18>
Republic of the Congo
The Republic of the Congo ( , ), also known as Congo-Brazzaville, the Congo Republic, West Congo, ROC or simply the Congo, is a country located in the western
coast of Central Africa. It is bordered by five countries: Gabon to its west; Cameroon to its northwest and the Central African Republic to its northeast; the
Democratic Republic of the Congo to the southeast and the Angolan exclave of Cabinda to its south; and the Atlantic Ocean to its southwest.
</item 18>

<item 19>
Estanislau da Silva
After Timor Leste achieved independence in 2002, Da Silva was appointed as the country's first Minister for Agriculture, Forestry and Fisheries. On 10 July
2006, he was sworn in as the First Deputy Prime Minister of Timor Leste. He was sworn in as the acting Prime Minister on 19 May 2007 to replace José Ramos-Horta
who had been elected President of the young nation. He left office when Xanana Gusmão was sworn in as Prime Minister on 8 August 2007, following the June 2007
parliamentary election.
</item 19>

<item 20>
British Togoland
Following the Second World War, the political status of British Togoland changed – it became a United Nations Trust Territory, although still administered by
the United Kingdom. During the decolonization of Africa, a plebiscite was organised in British Togoland in May 1956 to decide the future of the territory. A
majority of voters taking part voted to merge the territory with the neighbouring Gold Coast, a British Crown colony.
</item 20>

<item 21>
Guinea-Bissau
On the evening of 12 April 2012, members of the country's military staged a coup d'état and arrested the interim president and a leading presidential candidate.
Former vice chief of staff, General Mamadu Ture Kuruma, assumed control of the country in the transitional period and started negotiations with opposition
parties.
</item 21>

<item 22>
Guinea-Bissau
An armed rebellion beginning in 1956 by the African Party for the Independence of Guinea and Cape Verde (PAIGC) under the leadership of Amílcar Cabral gradually
consolidated its hold on then Portuguese Guinea. Unlike guerrilla movements in other Portuguese colonies, the PAIGC rapidly extended its military control over
large portions of the territory, aided by the jungle-like terrain, its easily reached borderlines with neighbouring allies, and large quantities of arms from
Cuba, China, the Soviet Union, and left-leaning African countries. Cuba also agreed to supply artillery experts, doctors, and technicians. The PAIGC even
managed to acquire a significant anti-aircraft capability in order to defend itself against aerial attack. By 1973, the PAIGC was in control of many parts of
Guinea, although the movement suffered a setback in January 1973 when Cabral was assassinated.
</item 22>

<item 23>
Nigeria
The new head of state, Ibrahim Babangida, declared himself president and commander in chief of the armed forces and the ruling Supreme Military Council. He set
1990 as the official deadline for a return to democratic governance. Babangida's tenure was marked by a flurry of political activity: he instituted the
International Monetary Fund's Structural Adjustment Program (SAP) to aid in the repayment of the country's crushing international debt, which most federal
revenue was dedicated to servicing. He enrolled Nigeria in the Organisation of the Islamic Conference, which aggravated religious tensions in the country.
</item 23>

<item 24>
European Union law
The European Commission is the main executive body of the European Union. Article 17(1) of the Treaty on European Union states the Commission should "promote
the general interest of the Union" while Article 17(3) adds that Commissioners should be "completely independent" and not "take instructions from any
Government". Under article 17(2), "Union legislative acts may only be adopted on the basis of a Commission proposal, except where the Treaties provide
otherwise." This means that the Commission has a monopoly on initiating the legislative procedure, although the Council is the "de facto catalyst of many
legislative initiatives". The Parliament can also formally request the Commission to submit a legislative proposal but the Commission can reject such a
suggestion, giving reasons. The Commission's President (currently an ex-Luxembourg Prime Minister, Jean-Claude Juncker) sets the agenda for the EU's work.
Decisions are taken by a simple majority vote, usually through a "written procedure" of circulating the proposals and adopting if there are no objections.
</item 24>

<item 25>
East Timor
34 ° S 125.34 ° E ﻿ / - 8.34; 125.34 Official languages Tetum Portuguese National languages 15 languages (show) Atauru Baikeno Bekais Bunak Fataluku Galoli
Habun Idalaka Kawaimina Kemak Makalero Makasae Makuva Mambai Tokodede Religion (2010) 96.9% Roman Catholic 3.1% other religions Demonym East Timorese Timorese
Maubere (informal) Government Unitary semi-presidential constitutional republic President Francisco Guterres Prime Minister Mari Alkatiri Legislature National
Parliament Formation Portuguese Timor 16th century Independence declared 28 November 1975 Annexation by Indonesia 17 July 1976 Administered by UNTAET 25 October
1999 Independence restored 20 May 2002 Area Total 15,410 km (5,950 sq mi) (154th) Water (%) negligible Population 2015 census 1,167,242 Density 78 / km (202.0 /
sq mi) GDP (PPP) 2017 estimate Total $4.567 billion Per capita $5,
</item 25>

<item 26>
President of the European Parliament
President of the European Parliament Logo of the Parliament Flag of the EU Incumbent Antonio Tajani since 17 January 2017 European Parliament Institutions of
the European Union Style Mr. President (When addressed in the Parliament) Status Presiding officer Member of European Parliament Residence Louise Weiss building
Seat Strasbourg, France Appointer European Parliament Term length Two years and six months, renewable once Inaugural holder Paul Henri Spaak / Robert Schuman
Formation 1952 / 1958 Deputy Vice President of the European Parliament Website europarl.europa.eu
</item 26>

<item 27>
Myanmar
For most of its independent years, the country has been engrossed in rampant ethnic strife and Burma's myriad ethnic groups have been involved in one of the
world's longest-running ongoing civil wars. During this time, the United Nations and several other organisations have reported consistent and systematic human
rights violations in the country. In 2011, the military junta was officially dissolved following a 2010 general election, and a nominally civilian government
was installed. While former military leaders still wield enormous power in the country, Burmese Military have taken steps toward relinquishing control of the
government. This, along with the release of Aung San Suu Kyi and political prisoners, has improved the country's human rights record and foreign relations, and
has led to the easing of trade and other economic sanctions. There is, however, continuing criticism of the government's treatment of the Muslim Rohingya
minority and its poor response to the religious clashes. In the landmark 2015 election, Aung San Suu Kyi's party won a majority in both houses, ending military
rule.
</item 27>

<item 28>
José Antunes Sobrinho
Brasília has also been the focus of modern-day literature. Published in 2008, The World In Grey: Dom Bosco's Prophecy, by author Ryan J. Lucero, tells an
apocalypticle story based on the famous prophecy from the late 19th century by the Italian saint Don Bosco. According to Don Bosco's prophecy: "Between
parallels 15 and 20, around a lake which shall be formed; A great civilization will thrive, and that will be the Promised Land." Brasília lies between the
parallels 15° S and 20° S, where an artificial lake (Paranoá Lake) was formed. Don Bosco is Brasília's patron saint.
</item 28>

<item 29>
Jeffrey Peterson
Philippines Society, a Washington, D.C. based private sector initiative chaired by U.S. Ambassador John Negroponte and former AIG Chairman Maurice "Hank"
Greenberg. A prominent picture of Peterson with Benigno Aquino III, former President of the Philippines, was set at the Malacañang Palace and featured in a 2017
print publication.According to Maricopa County's property records, Peterson owned a residence in the same condominium as Arizona Senator John McCain.
</item 29>

<item 30>
Prime Minister of New Zealand
The Prime Minister of New Zealand (Māori: Te Pirimia o Aotearoa) is the head of government of New Zealand. The incumbent Prime Minister, Jacinda Ardern, leader
of the New Zealand Labour Party, took office on 26 October 2017.
</item 30>

<item 31>
Namibia
Namibia (i/nəˈmɪbiə/, /næˈ-/), officially the Republic of Namibia (German:  Republik Namibia (help·info); Afrikaans: Republiek van Namibië) is a country in
southern Africa whose western border is the Atlantic Ocean. It shares land borders with Zambia and Angola to the north, Botswana to the east and South Africa to
the south and east. Although it does not border Zimbabwe, a part of less than 200 metres of the Zambezi River (essentially a small bulge in Botswana to achieve
a Botswana/Zambia micro-border) separates it from that country. Namibia gained independence from South Africa on 21 March 1990, following the Namibian War of
Independence. Its capital and largest city is Windhoek, and it is a member state of the United Nations (UN), the Southern African Development Community (SADC),
the African Union (AU), and the Commonwealth of Nations.
</item 31>

<item 32>
Denny Januar Ali
Denny Januar Ali, known as Denny JA (born 4 January 1963 in Palembang, South Sumatra) is an intellectual entrepreneur and best-selling author. He holds records
in the academic, political, social media, literature and cultural worlds in Indonesia.
</item 32>

<item 33>
United Nations Security Council Resolution 1264
United Nations Security Council resolution 1264, adopted unanimously on 15 September 1999, after recalling previous resolutions on East Timor (Timor-Leste), the
Council authorised the establishment of the multinational International Force for East Timor (INTERFET) to restore peace and security in the territory,
facilitate humanitarian assistance and protect the United Nations Mission in East Timor (UNAMET).
</item 33>

<item 34>
Frédéric Bintsamou
In April 2007, Bintsamou signed a peace agreement with the central government in Brazzaville. Under the agreement, Bintsamou was to disband his militia in
exchange for a position as a deputy minister responsible for peace and reparations.
</item 34>

<item 35>
Myanmar
Myanmar has received extensive military aid from China in the past Myanmar has been a member of ASEAN since 1997. Though it gave up its turn to hold the ASEAN
chair and host the ASEAN Summit in 2006, it chaired the forum and hosted the summit in 2014. In November 2008, Myanmar's political situation with neighbouring
Bangladesh became tense as they began searching for natural gas in a disputed block of the Bay of Bengal. Controversy surrounding the Rohingya population also
remains an issue between Bangladesh and Myanmar.
</item 35>

<item 36>
Governor-General of the Philippines
Governor - General of the Philippines Residence Fort San Pedro (1565 -- 1572) Palacio del Gobernador (1572 -- 1863) Malacañang Palace (1863 -- 1945) Mansion
House (1942 -- 1945) Appointer Viceroy of New Spain Monarch of Spain Monarch of Great Britain President of the United States Emperor of Japan Precursor Various,
the barangay system Formation 27 April 1565 First holder Miguel López de Legazpi (under Spain) Dawsonne Drake (under Great Britain) Wesley Merritt (under the
United States) Masaharu Homma (under Japan) Final holder Diego de los Ríos (under Spain) Dawsonne Drake (under Great Britain) Frank Murphy (under the United
States) Tomoyuki Yamashita (under Japan) Abolished 6 October 1945 Succession President of the Philippines
</item 36>

<item 37>
Lionel Medeiros
Lionel Jesus Gonçalves Medeiros (born 14 April 1977 in Orléans, France) is a Portuguese retired footballer who played as a central defender.
</item 37>

<item 38>
Somalis
A referendum was held in neighboring Djibouti (then known as French Somaliland) in 1958, on the eve of Somalia's independence in 1960, to decide whether or not
to join the Somali Republic or to remain with France. The referendum turned out in favour of a continued association with France, largely due to a combined yes
vote by the sizable Afar ethnic group and resident Europeans. There was also widespread vote rigging, with the French expelling thousands of Somalis before the
referendum reached the polls. The majority of those who voted no were Somalis who were strongly in favour of joining a united Somalia, as had been proposed by
Mahmoud Harbi, Vice President of the Government Council. Harbi was killed in a plane crash two years later. Djibouti finally gained its independence from France
in 1977, and Hassan Gouled Aptidon, a Somali who had campaigned for a yes vote in the referendum of 1958, eventually wound up as Djibouti's first president
(1977–1991).
</item 38>

<item 39>
Sheikh Mukhtar Mohamed Hussein
Sheikh Mukhtar Mohamed Hussein (, ‎; 1912 – June 12, 2012) was the speaker of the Somali parliament, and briefly an interim President of Somalia in 1969.
</item 39>

<item 40>
Brunei
Brunei ( ), officially the Nation of Brunei, the Abode of Peace (, Jawi: ), is a country located on the north coast of the island of Borneo in Southeast Asia.
Apart from its coastline with the South China Sea, the country is completely surrounded by the Malaysian state of Sarawak. It is separated into two parts by the
Sarawak district of Limbang. Brunei is the only sovereign state completely on the island of Borneo; the remainder of the island's territory is divided between
the nations of Malaysia and Indonesia. Brunei's population was in .
</item 40>

<item 41>
Federalism
In Brazil, the fall of the monarchy in 1889 by a military coup d'état led to the rise of the presidential system, headed by Deodoro da Fonseca. Aided by
well-known jurist Ruy Barbosa, Fonseca established federalism in Brazil by decree, but this system of government would be confirmed by every Brazilian
constitution since 1891, although some of them would distort some of the federalist principles. The 1937 Constitution, for example, granted the federal
government the authority to appoint State Governors (called interventors) at will, thus centralizing power in the hands of President Getúlio Vargas. Brazil also
uses the Fonseca system to regulate interstate trade. Brazil is one of the biggest federal governments.
</item 41>

<item 42>
Sisowath Monireth
Prince Sisowath Monireth (; November 25, 1909 – September 1975) was Prime Minister of Cambodia, during the French Protectorate Period, from October 17, 1945 to
December 15, 1946. One of the most prominent members of the Sisowath line of the royal family at the time, he had earlier been passed over for the throne by the
French authorities in favor of Norodom Sihanouk, whom they considered to be more pliable. The prince, however, remained heir to the throne under Sihanouk's
reign.
</item 42>

<item 43>
Republic of the Congo
Transport in the Republic of the Congo includes land, air and water transportation. The country's rail system was built by forced laborers during the 1930s and
largely remains in operation. There are also over 1000 km of paved roads and two major international airports (Maya-Maya Airport and Pointe Noire Airport) which
have flights to Paris and many African cities. The country also has a large port on the Atlantic Ocean at Pointe-Noire and others along the Congo River at
Brazzaville and Impfondo.
</item 43>

<item 44>
European Union law
[citation needed] Since Ireland refused to consent to changes in the Treaty of Lisbon 2007, there remains one Commissioner for each of the 28 member states,
including the President and the High Representative for Foreign and Security Policy (currently Federica Mogherini). The Commissioners (and most importantly, the
portfolios they will hold) are bargained over intensively by the member states. The Commissioners, as a block, are then subject to a qualified majority vote of
the Council to approve, and majority approval of the Parliament. The proposal to make the Commissioners be drawn from the elected Parliament, was not adopted in
the Treaty of Lisbon. This means Commissioners are, through the appointment process, the unelected subordinates of member state governments.
</item 44>

<item 45>
Djibouti
Djibouti ( (listen) jih-BOO-tee; Afar: Yibuuti, Arabic: جيبوتي‎ Jībūtī, French: Djibouti, Somali: Jabuuti, officially the Republic of Djibouti) is a country
located in the Horn of Africa. It is bordered by Eritrea in the north, Ethiopia in the west and south, and Somalia in the southeast. The remainder of the border
is formed by the Red Sea and the Gulf of Aden at the east. Djibouti occupies a total area of 23,200 km2 (8,958 sq mi). The state of Djibouti is predominantly
inhabited by two ethnic groups, the Somali and the Afar people, the Somalis being the major ethnic group of the country.
</item 45>

<item 46>
Mali
Until the military coup of 22 March 2012 and a second military coup in December 2012, Mali was a constitutional democracy governed by the Constitution of 12
January 1992, which was amended in 1999. The constitution provides for a separation of powers among the executive, legislative, and judicial branches of
government. The system of government can be described as "semi-presidential". Executive power is vested in a president, who is elected to a five-year term by
universal suffrage and is limited to two terms.
</item 46>

<item 47>
Norfolk Island
Territory of Norfolk Island Teratri a 'Norf'k Ailen (Norfuk) Flag Coat of arms Motto: ``Inasmuch ''Anthem:`` God Save the Queen'' (official) ``Come ye Blessed
''Status External Territory Capital Kingston 29 ° 02 ′ S 167 ° 57 ′ E ﻿ / ﻿ 29.03 ° S 167.95 ° E ﻿ / - 29.03; 167.95 Largest city Burnt Pine Official languages
English Norfuk Demonym Norfolk Islander Sovereign state Australia Government part of Australia Monarch Elizabeth II Administrator Eric Hutchinson Establishment
Separation from Colony of Tasmania 1 November 1856 Transfer of Territory from UK to Australia 1 July 1914 Area Total 34.6 km (13.4 sq mi) Water (%) negligible
Population 2016 census census 1,748 Density 61.9 / km (160.3 / sq mi) HDI (2008) 0.958 very high Currency Australian dollar (AUD) Time zone NFT (Norfolk Island
Time) (UTC + 11: 00) Drives on the left Calling code 672 ISO 3166 code NF Internet TLD.
</item 47>

<item 48>
David Dacko
David Dacko (; 24 March 1930 – 20 November 2003) was a Central African politician who served as the 1st President of the Central African Republic from 14 August
1960 to 1 January 1966, and 3rd President from 21 September 1979 to 1 September 1981. After his second removal from power in a "coup d'état" led by General
André Kolingba, he pursued an active career as an opposition politician and presidential candidate with many loyal supporters; Dacko was an important political
figure in the country for over 50 years.
</item 48>

<item 49>
Amílcar Cabral International Airport
Amílcar Cabral International Airport , also known as Sal International Airport, is the main international airport of Cabo Verde. The airport is named after the
revolutionary leader Amílcar Cabral. It is located two km west-southwest from Espargos on Sal Island. Sal was the main hub for the national airline, TACV; now
it serves as a base for carrier Cabo Verde Express. This airport was also one of NASA's locations for a facility to handle the Space Shuttle after reentering
from orbit.
</item 49>

<item 50>
Burundi
Burundi (, ), officially the Republic of Burundi (, ; , or ), is a landlocked country amid the African Great Lakes region where East and Central Africa
converge. It is bordered by Rwanda to the north, Tanzania to the east and southeast, and the Democratic Republic of the Congo to the west; Lake Tanganyika lies
along its southwestern border. The capital is Gitega, having moved from Bujumbura in February 2019.
</item 50>

<item 51>
John Wayne Airport
All three terminals, A, B and C, are within the same Thomas F. Riley building and security screened passengers can move "airside" between all terminal areas.
Security screening lanes exist in all three terminals adjacent to check in. All security screening areas also have a "fast track" lane for first class and elite
frequent fliers along with full TSA Pre Check availability based on TSA defined schedules. Switching between terminals indoors before security "landside" is
also possible, the check in counter areas between all three terminals have connecting walkways to allow access between all terminals. Complimentary Wi-Fi is
provided in all three terminals.
</item 51>

<item 52>
Marshall Islands
Legislative power lies with the Nitijela. The upper house of Parliament, called the Council of Iroij, is an advisory body comprising twelve tribal chiefs. The
executive branch consists of the President and the Presidential Cabinet, which consists of ten ministers appointed by the President with the approval of the
Nitijela. The twenty-four electoral districts into which the country is divided correspond to the inhabited islands and atolls. There are currently four
political parties in the Marshall Islands: Aelon̄ Kein Ad (AKA), United People's Party (UPP), Kien Eo Am (KEA) and United Democratic Party (UDP). Rule is shared
by the AKA and the UDP. The following senators are in the legislative body:
</item 52>

<item 53>
Samoa
Fiame Mata'afa Faumuina Mulinu’u II, one of the four highest-ranking paramount chiefs in the country, became Samoa's first Prime Minister. Two other paramount
chiefs at the time of independence were appointed joint heads of state for life. Tupua Tamasese Mea'ole died in 1963, leaving Malietoa Tanumafili II sole head
of state until his death on 11 May 2007, upon which Samoa changed from a constitutional monarchy to a parliamentary republic de facto. The next Head of State,
Tuiatua Tupua Tamasese Efi, was elected by the legislature on 17 June 2007 for a fixed five-year term, and was re-elected unopposed in July 2012.
</item 53>

<item 54>
T. F. Green Airport
T.F. Green International Airport (officially Theodore Francis Green Memorial State Airport) (IATA: PVD, ICAO: KPVD, FAA LID: PVD) is a public international
airport in Warwick, six miles (10 km) south of Providence, in Kent County, Rhode Island, United States. Opened in 1931, the airport was named for former Rhode
Island governor and longtime senator Theodore F. Green. Rebuilt in 1996, the renovated main terminal was named for former Rhode Island governor Bruce Sundlun.
It was the first state - owned airport in the United States.
</item 54>

<item 55>
Guinea-Bissau
Portuguese natives comprise a very small percentage of Guinea-Bissauans. After Guinea-Bissau gained independence, most of the Portuguese nationals left the
country. The country has a tiny Chinese population. These include traders and merchants of mixed Portuguese and Chinese ancestry from Macau, a former Asian
Portuguese colony.
</item 55>

<item 56>
Dwight D. Eisenhower
Eisenhower responded to the French defeat with the formation of the SEATO (Southeast Asia Treaty Organization) Alliance with the U.K., France, New Zealand and
Australia in defense of Vietnam against communism. At that time the French and Chinese reconvened Geneva peace talks; Eisenhower agreed the U.S. would
participate only as an observer. After France and the Communists agreed to a partition of Vietnam, Eisenhower rejected the agreement, offering military and
economic aid to southern Vietnam. Ambrose argues that Eisenhower, by not participating in the Geneva agreement, had kept the U.S out of Vietnam; nevertheless,
with the formation of SEATO, he had in the end put the U.S. back into the conflict.
</item 56>

<item 57>
President of the International Olympic Committee
President of the International Olympic Committee Président du Comité international olympique Olympic rings Incumbent Thomas Bach since 10 September 2013
International Olympic Committee Style His Excellency Member of IOC Executive Board Residence Lausanne Palace Seat IOC Headquarters, Lausanne, Switzerland
Appointer IOC Session Elected by the IOC Members by secret ballot Term length Eight years Renewable once for four years Constituting instrument Olympic Charter
Formation 1894 First holder Demetrius Vikelas Website International Olympic Committee
</item 57>

<item 58>
Central African Republic
In the Ubangi-Shari Territorial Assembly election in 1957, MESAN captured 347,000 out of the total 356,000 votes, and won every legislative seat, which led to
Boganda being elected president of the Grand Council of French Equatorial Africa and vice-president of the Ubangi-Shari Government Council. Within a year, he
declared the establishment of the Central African Republic and served as the country's first prime minister. MESAN continued to exist, but its role was limited.
After Boganda's death in a plane crash on 29 March 1959, his cousin, David Dacko, took control of MESAN and became the country's first president after the CAR
had formally received independence from France. Dacko threw out his political rivals, including former Prime Minister and Mouvement d'évolution démocratique de
l'Afrique centrale (MEDAC), leader Abel Goumba, whom he forced into exile in France. With all opposition parties suppressed by November 1962, Dacko declared
MESAN as the official party of the state.
</item 58>

<item 59>
Josip Broz Tito
On 7 April 1963, the country changed its official name to the Socialist Federal Republic of Yugoslavia. Reforms encouraged private enterprise and greatly
relaxed restrictions on freedom of speech and religious expression. Tito subsequently went on a tour of the Americas. In Chile, two government ministers
resigned over his visit to that country. In the autumn of 1960 Tito met President Dwight D. Eisenhower at the United Nations General Assembly meeting. Tito and
Eisenhower discussed a range of issues from arms control to economic development. When Eisenhower remarked that Yugoslavia's neutralism was "neutral on his
side", Tito replied that neutralism did not imply passivity but meant "not taking sides".
</item 59>

<item 60>
Portugal
This in turn led to the establishment of the right-wing dictatorship of the Estado Novo under António de Oliveira Salazar in 1933. Portugal was one of only five
European countries to remain neutral in World War II. From the 1940s to the 1960s, Portugal was a founding member of NATO, OECD and the European Free Trade
Association (EFTA). Gradually, new economic development projects and relocation of mainland Portuguese citizens into the overseas provinces in Africa were
initiated, with Angola and Mozambique, as the largest and richest overseas territories, being the main targets of those initiatives. These actions were used to
affirm Portugal's status as a transcontinental nation and not as a colonial empire.
</item 60>

<item 61>
Tuvalu
A Naval Construction Battalion (Seabees) built a sea plane ramp on the lagoon side of Fongafale islet for seaplane operations by both short and long range
seaplanes and a compacted coral runway was also constructed on Fongafale, with runways also constructed to create Nanumea Airfield and Nukufetau Airfield. USN
Patrol Torpedo Boats (PTs) were based at Funafuti from 2 November 1942 to 11 May 1944.
</item 61>

<item 62>
Tsili Tsili Airfield
Tsili Tsili (Tsile-Tsile) Airfield is a former World War II airfield in Morobe Province, Papua New Guinea. The airfield was abandoned after the war and today
has almost totally returned to its natural state.
</item 62>

<item 63>
Cabinet of Franjo Gregurić
The Third Government of the Republic of Croatia () or The Government of National Unity (Croatian: "Vlada nacionalnog jedinstva") was the Croatian Government
cabinet led by Prime Minister Franjo Gregurić. It was announced on 17 July 1991 in response to the escalation of the Croatian War of Independence. It was the
3rd cabinet of Croatia since the first multi-party elections, and its term ended on 12 August 1992 after the first parliamentary election under the 1990
Croatian Constitution. During the term of this cabinet Croatia gained internationally diplomatic recognition and became a member of the United Nations.
</item 63>

<item 64>
Dwight D. Eisenhower
In late 1954, Gen. J. Lawton Collins was made ambassador to "Free Vietnam" (the term South Vietnam came into use in 1955), effectively elevating the country to
sovereign status. Collins' instructions were to support the leader Ngo Dinh Diem in subverting communism, by helping him to build an army and wage a military
campaign. In February 1955, Eisenhower dispatched the first American soldiers to Vietnam as military advisors to Diem's army. After Diem announced the formation
of the Republic of Vietnam (RVN, commonly known as South Vietnam) in October, Eisenhower immediately recognized the new state and offered military, economic,
and technical assistance.
</item 64>

<item 65>
Leaders of the Vietnam War
He left his country on a French steamer in 1911 and traveled extensively around the world participating actively in the Communist International before returning
to Vietnam in 1941. He then organized and led the Viet Minh to fight for Vietnamese Independence. He became more popular for his declaration of Vietnam
independence from France, which paraphrased a part of the U.S declaration of independence that says ``All men are created equal... ''Since 1945, he became a
prime minister and president of the Democratic Republic of Vietnam (North Vietnam). In the late 1950s, Ho Chi Minh organized another communist guerrilla
movement widely known as Viet Cong in South Vietnam.
</item 65>

<item 66>
Leonard Shayo
Leonard Shayo (born 1948) is a Tanzanian politician and member of the Demokrasia Makini party. Running as the party's presidential candidate in the 14 December
2005 elections, Shayo placed ninth out of ten candidates, receiving 0.15% of the vote.
</item 66>

<item 67>
Samoa
After repeated efforts by the Samoan independence movement, the New Zealand Western Samoa Act 1961 of 24 November 1961 granted Samoa independence effective 1
January 1962, upon which the Trusteeship Agreement terminated. Samoa also signed a friendship treaty with New Zealand. Samoa, the first small-island country in
the Pacific to become independent, joined the Commonwealth of Nations on 28 August 1970. While independence was achieved at the beginning of January, Samoa
annually celebrates 1 June as its independence day.
</item 67>

<item 68>
José Antunes Sobrinho
The city has a unique status in Brazil, as it is an administrative division rather than a legal municipality like other cities in Brazil. The name 'Brasília' is
commonly used as a synonym for the Federal District through synecdoche; However, the Federal District is composed of 31 administrative regions, only one of
which is Brasília proper, with a population of 209,926 in a 2011 survey; Demographic publications generally do not make this distinction and list the population
of Brasília as synonymous with the population of the Federal District, considering the whole of it as its metropolitan area. The city was one of the main host
cities of the 2014 FIFA World Cup. Additionally, Brasília hosted the 2013 FIFA Confederations Cup.
</item 68>

<item 69>
Boris Tadić
Boris Tadić (, ; born 15 January 1958) is a Serbian politician who served as President of Serbia from 2004 to 2012. He was elected to his first term on 27 June
2004, when Serbia was part of Serbia and Montenegro, and re-elected for a second term on 3 February 2008, this time as president of independent Serbia. He
resigned on 5 April 2012 in order to trigger an early election. Prior to his presidency, Tadić served as the last Minister of Telecommunications of the Federal
Republic of Yugoslavia and as the first Minister of Defence of Serbia and Montenegro. He is a psychologist by profession.
</item 69>

<item 70>
2011 Latvian presidential election
Indirect presidential elections were held in Latvia on 2 June 2011. Incumbent president Valdis Zatlers was standing again, as well as Andris Bērziņš (Saeima
member for the Union of Greens and Farmers), a former head of SEB Unibanka (not to be confused with Andris Bērziņš, former PM from Latvia's First Party/Latvian
Way); Bērziņš was nominated by five Saeima members of the Union of Greens and Farmers just two days before the nomination deadline, although the party was
assumed to back Zatlers for reelection.
</item 70>

<item 71>
Namibia
The Namibian Constitution adopted in February 1990 incorporated protection for human rights, compensation for state expropriations of private property, an
independent judiciary and an executive presidency (the constituent assembly became the national assembly). The country officially became independent on 21 March
1990. Sam Nujoma was sworn in as the first President of Namibia watched by Nelson Mandela (who had been released from prison the previous month) and
representatives from 147 countries, including 20 heads of state. Walvis Bay was ceded to Namibia in 1994 upon the end of Apartheid in South Africa.[citation
needed]
</item 71>

<item 72>
Egypt
On 18 January 2014, the interim government successfully institutionalised a more secular constitution. The president is elected to a four-year term and may
serve 2 terms. The parliament may impeach the president. Under the constitution, there is a guarantee of gender equality and absolute freedom of thought. The
military retains the ability to appoint the national Minister of Defence for the next 8 years. Under the constitution, political parties may not be based on
"religion, race, gender or geography".
</item 72>

<item 73>
East Timor
Democratic Republic of Timor - Leste Repúblika Demokrátika Timór Lorosa'e (Tetum) República Democrática de Timor - Leste (Portuguese) Flag Coat of arms Motto:
Unidade, Acção, Progresso (Portuguese) Unidade, Asaun, Progresu (Tetum) (English: ``Unity, Action, Progress '') Anthem: Pátria (Portuguese) (English:``
Fatherland'') Capital and largest city Dili 8 ° 20 ′ S 125 ° 20 ′ E ﻿ / ﻿ 8.34 ° S 125.34 ° E ﻿ / - 8.34; 125.34 Coordinates: 8 ° 20 ′ S 125 ° 20 ′ E ﻿ / ﻿ 8.34
° S 125.34 ° E ﻿ / - 8.34; 125.
</item 73>

<item 74>
Incheon International Airport
The airport opened for business in early 2001 to replace the older Gimpo International Airport, which now serves mostly domestic destinations plus shuttle
flights to alternate airports in China, Japan, and Taiwan.
</item 74>

<item 75>
Republic of the Congo
The Republic of the Congo (French: République du Congo), also known as the Congo - Brazzaville, the Congo Republic, West Congo, the former French Congo, or
simply the Congo, is a country in Central Africa. It is bordered by five countries: Gabon and the Atlantic Ocean to the west; Cameroon to the northwest; the
Central African Republic to the northeast; the Democratic Republic of the Congo to the east and south; and the Angolan exclave of Cabinda to the southwest.
</item 75>

<item 76>
Thailand
Thailand (/ ˈtaɪlænd / TY - land), officially the Kingdom of Thailand and formerly known as Siam, is a country at the center of the Southeast Asian Indochinese
peninsula composed of 76 provinces. At 513,120 km (198,120 sq mi) and over 68 million people, Thailand is the world's 50th largest country by total area and the
21st-most - populous country. The capital and largest city is Bangkok, a special administrative area. Thailand is bordered to the north by Myanmar and Laos, to
the east by Laos and Cambodia, to the south by the Gulf of Thailand and Malaysia, and to the west by the Andaman Sea and the southern extremity of Myanmar. Its
maritime boundaries include Vietnam in the Gulf of Thailand to the southeast, and Indonesia and India on the Andaman Sea to the southwest. Although nominally a
constitutional monarchy and parliamentary democracy, the most recent coup in 2014 established a de facto military dictatorship.
</item 76>

<item 77>
Myanmar
The impact of the post-election reforms has been observed in numerous areas, including ASEAN's approval of Myanmar's bid for the position of ASEAN chair in
2014; the visit by United States Secretary of State Hillary Clinton in December 2011 for the encouragement of further progress, which was the first visit by a
Secretary of State in more than fifty years, during which Clinton met with the Burmese president and former military commander Thein Sein, as well as opposition
leader Aung San Suu Kyi; and the participation of Aung San Suu Kyi's National League for Democracy (NLD) party in the 2012 by-elections, facilitated by the
government's abolition of the laws that previously barred the NLD. As of July 2013, about 100 political prisoners remain imprisoned, while conflict between the
Burmese Army and local insurgent groups continues.
</item 77>

<item 78>
East Timor
567 billion Per capita $5,479 (148th) GDP (nominal) 2014 estimate Total $2.498 billion Per capita $3,330 HDI (2015) 0.605 medium 133rd Currency United States
Dollar (USD) Time zone (UTC + 9) Drives on the left Calling code + 670 ISO 3166 code TL Internet TLD. tl Website timor-leste.gov.tl Fifteen further ``national
languages ''are recognised by the Constitution. Centavo coins also used.. tp has been phased out.
</item 78>

<item 79>
Josip Broz Tito
Because of its neutrality, Yugoslavia would often be rare among Communist countries to have diplomatic relations with right-wing, anti-Communist governments.
For example, Yugoslavia was the only communist country allowed to have an embassy in Alfredo Stroessner's Paraguay. One notable exception to Yugoslavia's
neutral stance toward anti-communist countries was Chile under Pinochet; Yugoslavia was one of many countries which severed diplomatic relations with Chile
after Salvador Allende was overthrown. Yugoslavia also provided military aid and arms supplies to staunchly anti-Communist regimes such as that of Guatemala
under Kjell Eugenio Laugerud García.
</item 79>

<item 80>
Saint Helena
There are fifteen seats in the Legislative Council of Saint Helena, a unicameral legislature, in addition to a Speaker and a Deputy Speaker. Twelve of the
fifteen members are elected in elections held every four years. The three ex officio members are the Chief Secretary, Financial Secretary and Attorney General.
The Executive Council is presided over by the Governor, and consists of three ex officio officers and five elected members of the Legislative Council appointed
by the Governor. There is no elected Chief Minister, and the Governor acts as the head of government. In January 2013 it was proposed that the Executive Council
would be led by a "Chief Councillor" who would be elected by the members of the Legislative Council and would nominate the other members of the Executive
Council. These proposals were put to a referendum on 23 March 2013 where they were defeated by 158 votes to 42 on a 10% turnout.
</item 80>

<item 81>
Freeflight International Airport
Freeflight International Airport, also known as Dyess Army Airfield, is a military airbase at Roi-Namur on Kwajalein Atoll, Marshall Islands. It is owned by the
United States Army. This airport is assigned the location identifier ROI by the FAA, but has received no designation by the IATA.
</item 81>

<item 82>
Guinea-Bissau
Only 14% of the population speaks Portuguese, established as the official language in the colonial period. Almost half the population (44%) speaks Crioulo, a
Portuguese-based creole language, and the remainder speak a variety of native African languages. The main religions are African traditional religions and Islam;
there is a Christian (mostly Roman Catholic) minority. The country's per-capita gross domestic product is one of the lowest in the world.
</item 82>

<item 83>
Father of the Nation
In postcolonial Africa, "father of the nation" was a title used by many leaders both to refer to their role in the independence movement as a source of
legitimacy, and to use paternalist symbolism as a source of continued popularity. On Joseph Stalin's seventieth birthday in 1949, he was bestowed with the title
"Father of Nations" for his establishment of "people's democracies" in countries occupied by the USSR after World War II.The title "Father of the Nation" is
sometimes politically contested. The 1972 Constitution of Bangladesh declared Sheikh Mujibur Rahman to be "father of the nation". The BNP government removed
this in 2004, to the protests of the oppostition Awami League, led by Rahman's daughter Sheikh Hasina. A motion in the Parliament of Slovakia to proclaim
controversial pre-war leader Andrej Hlinka "father of the nation" barely failed in September 2007.
</item 83>

<item 84>
Steven Lamy
Steven Lamy is a professor of international relations and a Vice Dean for the USC Dana and David Dornsife College of Letters, Arts and Sciences at the
University of Southern California. He is also a past Director of the University of Southern California School of International Relations.
</item 84>

<item 85>
Muammar Gaddafi
Rising numbers of reformist technocrats attained positions in the country's governance; best known was Gaddafi's son and heir apparent Saif al-Islam Gaddafi,
who was openly critical of Libya's human rights record. He led a group who proposed the drafting of the new constitution, although it was never adopted, and in
October 2009 was appointed to head the PSLC. Involved in encouraging tourism, Saif founded several privately run media channels in 2008, but after criticising
the government they were nationalised in 2009. In October 2010, Gaddafi apologized to African leaders on behalf of Arab nations for their involvement in the
African slave trade.
</item 85>

<item 86>
Guinea-Bissau
Beginning around 2005, drug traffickers based in Latin America began to use Guinea-Bissau, along with several neighboring West African nations, as a
transshipment point to Europe for cocaine. The nation was described by a United Nations official as being at risk for becoming a "narco-state". The government
and the military have done little to stop drug trafficking, which increased after the 2012 coup d'état.
</item 86>

<item 87>
Lieutenant Governor of Texas
Lieutenant Governor and President of the Senate of Texas Seal of the Lieutenant Governor Incumbent Dan Patrick since January 20, 2015 Style The Honorable Term
length Four years, no term limits Inaugural holder Albert Clinton Horton 1846 Formation Texas Constitution Website Office of the Lieutenant Governor
</item 87>

<item 88>
Territory of Papua
In 1949, the Territory and the Territory of New Guinea were established in an administrative union by the name of the Territory of Papua and New Guinea. That
administrative union was renamed as Papua New Guinea in 1971. Notwithstanding that it was part of an administrative union, the Territory of Papua at all times
retained a distinct legal status and identity; it was a Possession of the Crown whereas the Territory of New Guinea was initially a League of Nations mandate
territory and subsequently a United Nations trust territory. This important legal and political distinction remained until the advent of the Independent State
of Papua New Guinea in 1975.
</item 88>

<item 89>
Commissioner of Transport for London
The Commissioner of Transport for London has management responsibility for Transport for London (TfL) and hence for the transport system throughout the City of
London and Greater London in the United Kingdom. TfL is controlled by a board whose members are appointed by the Mayor of London, who also chairs the Board. The
Commissioner reports to the board and leads a management team with individual functional responsibilities.
</item 89>

<item 90>
Halifax International Airport Authority
The Halifax International Airport Authority (HIAA) is a Canadian airport authority charged with operating Halifax Stanfield International Airport on behalf of
Transport Canada.
</item 90>

<item 91>
East African Community
South Sudan was eventually approved for membership to the bloc in March 2016, and signed a treaty of accession in April 2016. It had six months to ratify the
agreement, which it did on 5 September, at which point it formally acceded to the community. It does not yet participate to the same extent as the other
members.
</item 91>

<item 92>
Fidelia Njeze
Fidelia Akuabata Njeze (born 8 June 1964) is the current Nigerian Ambassador to Switzerland and Liechtenstein. Njeze was previously appointed Nigerian minister
of Aviation on 6 April 2010, when Acting President Goodluck Jonathan announced his new cabinet. Before that appointment, she served as Minister of State for
Agriculture and Water Resources and also Minister of State for Defence in the cabinet of late President Umaru Yar'Adua.
</item 92>

<item 93>
Dissolution of the Soviet Union
On December 7, 1989, the Communist Party of Lithuania under the leadership of Algirdas Brazauskas, split from the Communist Party of the Soviet Union and
abandoned its claim to have a constitutional ``leading role ''in politics. A smaller loyalist faction of the Communist Party, headed by hardliner Mykolas
Burokevičius, was established and remained affiliated with the CPSU. However, Lithuania's governing Communist Party was formally independent from Moscow's
control -- a first for Soviet Republics and a political earthquake that prompted Gorbachev to arrange a visit to Lithuania the following month in a futile
attempt to bring the local party back under control. The following year, the Communist Party lost power altogether in multiparty parliamentary elections which
had caused Vytautas Landsbergis to become the first non-Communist president of Lithuania since its forced incorporation into the USSR.
</item 93>

<item 94>
Republic of the Congo
The capital, Brazzaville, is located on the Congo River, in the south of the country, immediately across from Kinshasa, the capital of the Democratic Republic
of the Congo.
</item 94>

<item 95>
Ofu Airport
Ofu Airport is a public airport located one mile (2 km) southeast of the village of Ofu on the island of Ofu in American Samoa, an unincorporated territory of
the United States. This airport is publicly owned by Government of American Samoa.
</item 95>

<item 96>
United Nations General Assembly resolution ES-10/L.22
On 6 December 2017, US President Donald Trump said that he would recognise Jerusalem as Israel's capital and begin the process of moving the embassy from Tel
Aviv to Jerusalem. This was a departure from previous Security Council resolutions and prevailing international norms (where no state either recognises
Jerusalem as a national capital nor has an embassy there).
</item 96>

<item 97>
Kuala Lumpur International Airport
Kuala Lumpur International Airport (KLIA) (Malay: Lapangan Terbang Antarabangsa Kuala Lumpur) (IATA: KUL, ICAO: WMKK) is Malaysia's main international airport
and one of the major airports in South East Asia. It is located in Sepang district of Selangor, approximately 45 kilometres (28 mi) south of Kuala Lumpur city
centre and serves the Greater Klang Valley conurbation.
</item 97>

<item 98>
Indonesia–Timor Leste Commission of Truth and Friendship
The Indonesia–Timor Leste Commission on Truth and Friendship was a truth commission established jointly by the governments of Indonesia and East Timor in August
2005. The commission was officially created to investigate acts of violence that occurred around the independence referendum held in East Timor in 1999 and
sought to find the "conclusive truth" behind the events. After holding private hearings and document reviews, the commission handed in the final report on July
15, 2008 to the presidents of both nations, and was fully endorsed by Indonesian President Susilo Bambang Yudhoyono, providing the first acknowledgement by the
government of Indonesia of the human rights violations committed by state institutions in Timor. The commission is notable for being the first modern truth
commission to be bilateral.
</item 98>

<item 99>
Lion Air
BULLET::::- On 4 March 2006, Lion Air Flight 8987, a McDonnell Douglas MD-82, crashed after landing at Juanda International Airport. Reverse thrust was used
during landing, although the left thrust reverser was stated to be out of service. This caused the aircraft to veer to the right and skid off the runway, coming
to rest about from the approach end of the runway. There were no fatalities, but the aircraft was badly damaged and later written off.
</item 99>

<item 100>
Embassy of the Philippines, Bandar Seri Begawan
The Embassy of the Philippines in Bandar Seri Begawan is the diplomatic mission of the Republic of the Philippines to the Sultanate of Brunei. Opened in 1984
after Brunei gained independence from the United Kingdom, it is currently located in the Diplomatic Enclave of Bandar Seri Begawan, behind the offices of the
country's Ministry of Culture, Youth and Sports.
</item 100>
=== END ITEM id=85fb096594e9d46a ===
