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

=== ITEM id=82542fa43c384107 ===
Gold sentences and facts:
Sentence 0: Kuhinjica (Serbian Cyrillic: Кухињица) is a popular culinary magazine in Serbia, published by Scorpion production. The first issue came out in April 2007. Besides the magazine, there are also a TV serial and a web site with more than 15.000 recipes.
  Fact 0.0: Kuhinjica (Serbian Cyrillic: Кухињица) is a popular culinary magazine in Serbia.
  Fact 0.1: Kuhinjica is published by Scorpion production.
  Fact 0.2: The first issue of Kuhinjica came out in April 2007.
  Fact 0.3: Besides the magazine, Kuhinjica also has a TV serial.
  Fact 0.4: Besides the magazine, Kuhinjica also has a web site with more than 15.000 recipes.
Sentence 1: Media in Pristina have followed all elections held in Kosova, especially a great impact was noted in Kosova local elections, 2013,where media dedicated most of their time in political debates,advertisements and political parties programs.
  Fact 1.0: Media in Pristina have followed all elections held in Kosova.
  Fact 1.1: A great impact was noted in the Kosova local elections of 2013.
  Fact 1.2: Media in Pristina dedicated most of their time in the 2013 Kosova local elections to political debates, advertisements and political parties' programs.
Sentence 2: Serbian (српски / srpski, pronounced [sr̩̂pskiː]) is the standardized variety of the Serbo-Croatian language mainly used by Serbs. It is the official language of Serbia, co-official in the territory of Kosovo, and one of the three official languages of Bosnia and Herzegovina. In addition, it is a recognized minority language in Montenegro, where it is spoken by the relative majority of the population, as well as in Croatia, North Macedonia, Romania, Hungary, Slovakia, and the Czech Republic.
  Fact 2.0: Serbian (српски / srpski, pronounced [sr̩̂pskiː]) is the standardized variety of the Serbo-Croatian language mainly used by Serbs.
  Fact 2.1: Serbian is the official language of Serbia.
  Fact 2.2: Serbian is co-official in the territory of Kosovo.
  Fact 2.3: Serbian is one of the three official languages of Bosnia and Herzegovina.
  Fact 2.4: Serbian is a recognized minority language in Montenegro.
  Fact 2.5: Serbian is spoken by the relative majority of the population in Montenegro.
  Fact 2.6: Serbian is a recognized minority language in Croatia, North Macedonia, Romania, Hungary, Slovakia, and the Czech Republic.

Retrieved items:
<item 1>
Serbian language
Serbian (српски / srpski, pronounced [sr̩̂pskiː]) is the standardized variety of the Serbo-Croatian language mainly used by Serbs. It is the official language
of Serbia, co-official in the territory of Kosovo, and one of the three official languages of Bosnia and Herzegovina. In addition, it is a recognized minority
language in Montenegro, where it is spoken by the relative majority of the population, as well as in Croatia, North Macedonia, Romania, Hungary, Slovakia, and
the Czech Republic.
</item 1>

<item 2>
Communications in Somalia
There are a number of radio news agencies based in Somalia. Established during the colonial period, Radio Mogadishu initially broadcast news items in both
Somali and Italian. The station was modernized with Russian assistance following independence in 1960, and began offering home service in Somali, Amharic and
Oromo. After closing down operations in the early 1990s due to the civil war, the station was officially re-opened in the early 2000s by the Transitional
National Government. In the late 2000s, Radio Mogadishu also launched a complementary website of the same name, with news items in Somali, Arabic and English.
</item 2>

<item 3>
Jabukovac, Negotin
Jabukovac (, , derived from "Jabuka" - apple) is a village in Serbia. It is located in the municipality of Negotin, in the Bor District, near the borders
between Serbia, Romania and Bulgaria.
</item 3>

<item 4>
Kovilje
Kovilje is a village in the municipality of Ivanjica, Serbia. According to the 2011 census, the village has a population of 18 inhabitants. It is situated
between Mountains Golija and Javor in central Serbia.
</item 4>

<item 5>
Kranj railway station
Kranj railway station () is the railway station in Kranj, the third largest municipality and fourth largest city in Slovenia. The station is located on the
railway line between Ljubljana, the capital city of Slovenia, and Villach, Austria.
</item 5>

<item 6>
Kinyarwanda
Kinyarwanda (), known as Urufumbira in Kisoro, Uganda, is an official language of Rwanda and a dialect of the Rwanda-Rundi language spoken by at least 12
million people in Rwanda, Eastern Democratic Republic of the Congo and adjacent parts of southern Uganda (the mutually intelligible Kirundi dialect is the
official language of neighbouring Burundi). Kinyabwisha and Kinyamulenge are the mutually intelligible dialects spoken in North Kivu and South Kivu provinces of
neighbouring DR Congo.
</item 6>

<item 7>
Dialect
The classification of speech varieties as dialects or languages and their relationship to other varieties of speech can be controversial and the verdicts
inconsistent. English and Serbo-Croatian illustrate the point. English and Serbo-Croatian each have two major variants (British and American English, and
Serbian and Croatian, respectively), along with numerous other varieties. For political reasons, analyzing these varieties as "languages" or "dialects" yields
inconsistent results: British and American English, spoken by close political and military allies, are almost universally regarded as dialects of a single
language, whereas the standard languages of Serbia and Croatia, which differ from each other to a similar extent as the dialects of English, are being treated
by some linguists from the region as distinct languages, largely because the two countries oscillate from being brotherly to being bitter enemies. (The
Serbo-Croatian language article deals with this topic much more fully.)
</item 7>

<item 8>
Kanije Eyalet
The province of Kanije was established in 1600 after the town of Kanije was captured from Habsburgs. This newly conquered area was joined with territory of
Zigetvar Province, which was formed in 1596 from some sanjaks of Budin Province (which had been expanded as a result of the Ottoman territorial gains during the
Long War) and Bosnia Province. The Kanije Eyalet existed until the capture of Kanije by Habsburg Monarchy in 1690. It was formally ceded to Habsburg Monarchy by
the Treaty of Karlowitz in 1699.
</item 8>

<item 9>
CJBC-FM
CJBC-FM is a public Canadian radio station, broadcasting at 90.3 MHz in Toronto, Ontario. A French-language station, it airs the programming of Radio-Canada's
Ici Musique network. CJBC's studios are located in the Canadian Broadcasting Centre, while its transmitter is located atop First Canadian Place in Toronto's
Financial District.
</item 9>

<item 10>
Kuhinjica
Kuhinjica (Serbian Cyrillic: Кухињица) is a popular culinary magazine in Serbia, published by Scorpion production. The first issue came out in April 2007.
Besides the magazine, there are also a TV serial and a web site with more than 15.000 recipes.
</item 10>

<item 11>
University of Kolwezi
The University of Kalemie (UNIKOL) is a public university in the Democratic Republic of the Congo, located in the province of Katanga, city of Kolwezi. At its
creation, it was an "Extension of the University of Lubumbashi", then called "University Centre of Kolwezi (C.U.K.)". Instruction is in French.
</item 11>

<item 12>
Donja Borina
Donja Borina () is a village in Serbia. It is situated in the Mali Zvornik municipality, in the Mačva District of Central Serbia. The village has a Serb ethnic
majority and its population was 1,731 in 2002.
</item 12>

<item 13>
Czech language
The languages have not undergone the deliberate highlighting of minor linguistic differences in the name of nationalism as has occurred in the Bosnian, Serbian
and Croatian standards of Serbo-Croatian. However, most Slavic languages (including Czech) have been distanced in this way from Russian influences because of
widespread public resentment against the former Soviet Union (which occupied Czechoslovakia in 1968). Czech and Slovak form a dialect continuum, with great
similarity between neighboring Czech and Slovak dialects. (See "Dialects" below.)
</item 13>

<item 14>
Media in Pristina
Media in Pristina have followed all elections held in Kosova, especially a great impact was noted in Kosova local elections, 2013,where media dedicated most of
their time in political debates,advertisements and political parties programs.
</item 14>

<item 15>
Andrićev Venac
Andrićev Venac (; ) is a street and the surrounding urban neighborhood of Belgrade, the capital of Serbia. It is located in Belgrade's municipality of Stari
Grad. As the official seat of the President of Serbia is located in it, it became synonymous for the politics of the president.
</item 15>

<item 16>
Madagascar
The Malagasy language is of Malayo-Polynesian origin and is generally spoken throughout the island. The numerous dialects of Malagasy, which are generally
mutually intelligible, can be clustered under one of two subgroups: eastern Malagasy, spoken along the eastern forests and highlands including the Merina
dialect of Antananarivo, and western Malagasy, spoken across the western coastal plains. French became the official language during the colonial period, when
Madagascar came under the authority of France. In the first national Constitution of 1958, Malagasy and French were named the official languages of the Malagasy
Republic. Madagascar is a francophone country, and French is mostly spoken as a second language among the educated population and used for international
communication.No official languages were recorded in the Constitution of 1992, although Malagasy was identified as the national language. Nonetheless, many
sources still claimed that Malagasy and French were official languages, eventually leading a citizen to initiate a legal case against the state in April 2000,
on the grounds that the publication of official documents only in the French language was unconstitutional.
</item 16>

<item 17>
WUOT
WUOT (91.9 FM) is the National Public Radio member station in Knoxville, Tennessee. Owned by the University of Tennessee, it airs a mix of news, classical music
and jazz, along with programming from NPR, American Public Media and Public Radio International. The station is also broadcast on HD radio. It primarily
features classical music programming, but carries NPR news programs daily, as well as jazz music for ninety minutes every weeknight and all evening on Fridays
and folk music Saturday evenings. Its studios are located in the Communications Building on the UT campus.
</item 17>

<item 18>
Kiri Territory
Kiri Territory is an administrative region in the Mai-Ndombe District of Bandundu Province, Democratic Republic of the Congo. The headquarters is the town of
Kiri.
</item 18>

<item 19>
Madagascar
The High Constitutional Court observed in its decision that, in the absence of a language law, French still had the character of an official language.In the
Constitution of 2007, Malagasy remained the national language while official languages were reintroduced: Malagasy, French, and English. English was removed as
an official language from the constitution approved by voters in the November 2010 referendum. The outcome of the referendum, and its consequences for official
and national language policy, are not recognized by the political opposition, who cite lack of transparency and inclusiveness in the way the election was
organized by the High Transitional Authority.
</item 19>

<item 20>
KKVU
KKVU (104.5 FM, "U 104.5") is a commercial radio station licensed to Stevensville, Montana, serving the Missoula, Montana area, owned by Simmons Media Ventures,
LLC, through licensee Missoula Broadcasting Company, LLC. KKVU airs an Adult Top 40 music format.
</item 20>
=== END ITEM id=82542fa43c384107 ===

=== ITEM id=bd235f5cfa209fc3 ===
Gold sentences and facts:
Sentence 0: Thirty nations sent competitors, which was the highest number of participants at a Winter Games. New Zealand and Portugal took part in the Winter Olympic Games for the first time. Australia, Germany, and Japan returned after a 16-year absence. South Korea, Liechtenstein, and Turkey competed in 1948 but did not participate in the 1952 Games.
  Fact 0.0: Thirty nations sent competitors to the Winter Games.
  Fact 0.1: The number of nations sending competitors was the highest number of participants at a Winter Games.
  Fact 0.2: New Zealand took part in the Winter Olympic Games for the first time.
  Fact 0.3: Portugal took part in the Winter Olympic Games for the first time.
  Fact 0.4: Australia returned after a 16-year absence.
  Fact 0.5: Germany returned after a 16-year absence.
  Fact 0.6: Japan returned after a 16-year absence.
  Fact 0.7: South Korea competed in 1948 but did not participate in the 1952 Games.
  Fact 0.8: Liechtenstein competed in 1948 but did not participate in the 1952 Games.
  Fact 0.9: Turkey competed in 1948 but did not participate in the 1952 Games.
Sentence 1: The history of New Zealand dates back at least 700 years to when it was discovered and settled by Polynesians, who developed a distinct Māori culture centred on kinship links and land. The first European explorer to sight New Zealand was Dutch navigator Abel Tasman on 13 December 1642. The Dutch were also the first non-natives to explore and chart New Zealand's coastline. Captain James Cook, who reached New Zealand in October 1769 on the first of his three voyages, was the first European explorer to circumnavigate and map New Zealand. From the late 18th century, the country was regularly visited by explorers and other sailors, missionaries, traders and adventurers. In 1840 the Treaty of Waitangi was signed between the British Crown and various Māori chiefs, bringing New Zealand into the British Empire and giving Māori the same rights as British subjects. There was extensive British settlement throughout the rest of the century and into the early part of the next century. War and the imposition of a European economic and legal system led to most of New Zealand's land passing from Māori to Pākehā (European) ownership, and most Māori subsequently became impoverished.
  Fact 1.0: The history of New Zealand dates back at least 700 years.
  Fact 1.1: New Zealand was discovered and settled by Polynesians.
  Fact 1.2: The Polynesians who settled New Zealand developed a distinct Māori culture centred on kinship links and land.
  Fact 1.3: The first European explorer to sight New Zealand was Dutch navigator Abel Tasman.
  Fact 1.4: Abel Tasman sighted New Zealand on 13 December 1642.
  Fact 1.5: The Dutch were the first non-natives to explore and chart New Zealand's coastline.
  Fact 1.6: Captain James Cook reached New Zealand in October 1769 on the first of his three voyages.
  Fact 1.7: Captain James Cook was the first European explorer to circumnavigate and map New Zealand.
  Fact 1.8: From the late 18th century, the country was regularly visited by explorers and other sailors, missionaries, traders and adventurers.
  Fact 1.9: In 1840 the Treaty of Waitangi was signed between the British Crown and various Māori chiefs.
  Fact 1.10: The Treaty of Waitangi brought New Zealand into the British Empire.
  Fact 1.11: The Treaty of Waitangi gave Māori the same rights as British subjects.
  Fact 1.12: There was extensive British settlement throughout the rest of the 19th century.
  Fact 1.13: There was extensive British settlement into the early part of the 20th century.
  Fact 1.14: War and the imposition of a European economic and legal system led to most of New Zealand's land passing from Māori to Pākehā (European) ownership.
  Fact 1.15: Most Māori subsequently became impoverished.
Sentence 2: The Book Thief is a 2013 World War II war drama film directed by Brian Percival and starring Geoffrey Rush, Emily Watson, and Sophie Nélisse. The film is based on the 2005 novel The Book Thief by Markus Zusak and adapted by Michael Petroni. The film is about a young girl living with her adoptive German family during the Nazi era. Taught to read by her kind - hearted foster father, the girl begins ``borrowing ''books and sharing them with the Jewish refugee being sheltered by her foster parents in their home. The film features a musical score by Oscar - winning composer John Williams.
  Fact 2.0: The Book Thief is a 2013 World War II war drama film.
  Fact 2.1: The Book Thief was directed by Brian Percival.
  Fact 2.2: The Book Thief stars Geoffrey Rush, Emily Watson, and Sophie Nélisse.
  Fact 2.3: The Book Thief is based on the 2005 novel The Book Thief by Markus Zusak.
  Fact 2.4: Michael Petroni adapted the Book Thief film.
  Fact 2.5: The film is about a young girl living with her adoptive German family during the Nazi era.
  Fact 2.6: The girl is taught to read by her kind-hearted foster father.
  Fact 2.7: The girl begins borrowing books and sharing them with the Jewish refugee sheltered by her foster parents in their home.
  Fact 2.8: The film features a musical score by Oscar-winning composer John Williams.
Sentence 3: The Messenger is a 2002 Novel by Markus Zusak, and winner of the 2003 Children's Book Council of Australia Book of the Year Award.
  Fact 3.0: The Messenger is a 2002 novel by Markus Zusak.
  Fact 3.1: The Messenger won the 2003 Children's Book Council of Australia Book of the Year Award.

Retrieved items:
<item 1>
Sleen
Sleen is a village in Drenthe, Netherlands of about 2500 people. Sleen has been inhabited for centuries. Much ancient history can be found in the area,
particularly in the forests (which are planted, though). At birth and during the Republiek der Zeven Verenigde Nederlanden (Republic of the Seven United
Netherlands (1581–1795)). Sleen became the capital of one of the six “dingspels” (administrative areas) of Drenthe. When Drenthe was recognised as a province,
Sleen became a municipality capital, before it merged into the municipality of Coevorden.
</item 1>

<item 2>
Germans
By the Middle Ages, large numbers of Jews lived in the Holy Roman Empire and had assimilated into German culture, including many Jews who had previously
assimilated into French culture and had spoken a mixed Judeo-French language. Upon assimilating into German culture, the Jewish German peoples incorporated
major parts of the German language and elements of other European languages into a mixed language known as Yiddish. However tolerance and assimilation of Jews
in German society suddenly ended during the Crusades with many Jews being forcefully expelled from Germany and Western Yiddish disappeared as a language in
Germany over the centuries, with German Jewish people fully adopting the German language.
</item 2>

<item 3>
History of New Zealand
On 6 February 1840, Hobson and about forty Māori chiefs signed the Treaty of Waitangi at Waitangi in the Bay of Islands. Copies of the Treaty were subsequently
taken around the country to be signed by other chiefs. A significant number refused to sign or were not asked but, in total, more than five hundred Māori
eventually signed.
</item 3>

<item 4>
New York City
At the end of the Second Anglo-Dutch War, the English gained New Amsterdam (New York) in North America in exchange for Dutch control of Run, an Indonesian
island. Several intertribal wars among the Native Americans and some epidemics brought on by contact with the Europeans caused sizable population losses for the
Lenape between the years 1660 and 1670. By 1700, the Lenape population had diminished to 200.
</item 4>

<item 5>
Huguenots
One of the most prominent Huguenot refugees in the Netherlands was Pierre Bayle. He started teaching in Rotterdam, where he finished writing and publishing his
multi-volume masterpiece, Historical and Critical Dictionary. It became one of the 100 foundational texts of the US Library of Congress. Some Huguenot
descendants in the Netherlands may be noted by French family names, although they typically use Dutch given names. Due to the Huguenots' early ties with the
leadership of the Dutch Revolt and their own participation, some of the Dutch patriciate are of part-Huguenot descent. Some Huguenot families have kept alive
various traditions, such as the celebration and feast of their patron Saint Nicolas, similar to the Dutch Sint Nicolaas (Sinterklaas) feast.
</item 5>

<item 6>
Herbesthal railway station
Herbesthal railway station was the Prussian/German frontier station on the main railway from Germany into Belgium between 1843 and 1920. It opened to rail
traffic on 15 October 1843, and was thereby the oldest railway station frontier crossing in the world. It lost its border status on 10 January 1920, however, as
a result of changes mandated in the Treaty of Versailles, which left Herbesthal more than 10 km (6 miles) inside Belgium.
</item 6>

<item 7>
Tony Mulder
He was born in Rotterdam in 1955, and his family emigrated to Australia in 1957. He studied political science at the University of Tasmania.
</item 7>

<item 8>
State of Goshen
Located in Tswana territory west of the Transvaal, Goshen existed as an independent nation for a short period; from 1882 to 1883 as the State of Goshen and,
after unification with neighbouring Stellaland, as the United States of Stellaland (Dutch: "Verenigde Staten van Stellaland") from 1883 to 1885.
</item 8>

<item 9>
New Netherland
On August 27, 1664, four English frigates led by Richard Nicolls sailed into New Amsterdam's harbor and demanded New Netherland's surrender. They met no
resistance because numerous citizens' requests had gone unheeded for protection by a suitable Dutch garrison against ``the deplorable and tragic massacres ''by
the natives. That lack of adequate fortification, ammunition, and manpower made New Amsterdam defenseless, as well as the indifference from the West India
Company to previous pleas for reinforcement of men and ships against`` the continual troubles, threats, encroachments and invasions of the English neighbors.''
Stuyvesant negotiated successfully for good terms from his ``too powerful enemies ''. In the Articles of Transfer, he and his council secured the principle of
religious tolerance in Article VIII, which assured that New Netherlanders`` shall keep and enjoy the liberty of their consciences in religion'' under English
rule. The Articles were largely observed in New Amsterdam and the Hudson River Valley, but they were immediately violated by the English along the Delaware
River, where pillaging, looting, and arson were undertaken under the orders of English officer Sir Robert Carr, Kt.
</item 9>

<item 10>
Huguenots
Individual Huguenots settled at the Cape of Good Hope from as early as 1671 with the arrival of François Villion (Viljoen). The first Huguenot to arrive at the
Cape of Good Hope was however Maria de la Queillerie, wife of commander Jan van Riebeeck (and daughter of a Walloon church minister), who arrived on 6 April
1652 to establish a settlement at what is today Cape Town. The couple left for the Far East ten years later. On 31 December 1687 the first organised group of
Huguenots set sail from the Netherlands to the Dutch East India Company post at the Cape of Good Hope. The largest portion of the Huguenots to settle in the
Cape arrived between 1688 and 1689 in seven ships as part of the organised migration, but quite a few arrived as late as 1700; thereafter, the numbers declined
and only small groups arrived at a time.
</item 10>

<item 11>
The Diary of a Young Girl
The Diary of a Young Girl, also known as The Diary of Anne Frank, is a book of the writings from the Dutch language diary kept by Anne Frank while she was in
hiding for two years with her family during the Nazi occupation of the Netherlands. The family was apprehended in 1944, and Anne Frank died of typhus in the
Bergen - Belsen concentration camp in 1945. The diary was retrieved by Miep Gies, who gave it to Anne's father, Otto Frank, the family's only known survivor,
just after the war was over. The diary has since been published in more than 60 languages.
</item 11>

<item 12>
De Krant
Maandblad de Krant (formerly de Hollandse Krant) is a monthly magazine for Dutch immigrants in Canada and the United States. Since April 2008 it has been
published by Mokeham Publishing Inc. First in Penticton, British Columbia, in 2013 the publishing firm relocated to Oakville, Ontario. Previously it was
published by the Timmer Publishing Company in Langley. Maandblad de Krant is also known to its readers as De Krant, which is Dutch for "the Newspaper". It is
printed in a tabloid newspaper format and is the only North American publication that caters to Dutch immigrants. De Krant has a monthly column in West Frisian,
covering a quarter page. It is the only publication in North America that publishes original material in the West Frisian language.
</item 12>

<item 13>
Adolf Rudnicki
Adolf Rudnicki, born Aron Hirschhorn (February 19, 1912, Warsaw − November 14, 1990, Warsaw) was a Polish author and essayist, best known for his works about
The Holocaust and the Jewish resistance in Poland during World War II.
</item 13>

<item 14>
Huguenots
Some Huguenots fought in the Low Countries alongside the Dutch against Spain during the first years of the Dutch Revolt (1568–1609). The Dutch Republic rapidly
became a destination for Huguenot exiles. Early ties were already visible in the "Apologie" of William the Silent, condemning the Spanish Inquisition, which was
written by his court minister, the Huguenot Pierre L'Oyseleur, lord of Villiers. Louise de Coligny, daughter of the murdered Huguenot leader Gaspard de Coligny,
married William the Silent, leader of the Dutch (Calvinist) revolt against Spanish (Catholic) rule. As both spoke French in daily life, their court church in
the Prinsenhof in Delft held services in French. The practice has continued to the present day. The Prinsenhof is one of the 14 active Walloon churches of the
Dutch Reformed Church.
</item 14>

<item 15>
Art theft and looting during World War II
Art theft and looting occurred on a massive scale during World War II. It originated with the policies of the Axis countries, primarily Nazi Germany and Japan,
which systematically looted occupied territories. Near the end of the war the Soviet Union, in turn, began looting reclaimed and occupied territories. "The
grand scale of looted artwork by the Nazis has resulted in the loss of many pieces being scattered across the world." (Minyard, 2007)
</item 15>

<item 16>
The Coffee Trader
The Coffee Trader is a historical novel by David Liss, set in 17th-century Amsterdam. The story revolves around the activities of commodity trader Miguel
Lienzo, who is a Jewish refugee from the Portuguese Inquisition. Recovering from near financial ruin, he embarks on a coffee trading scheme with a Dutch woman,
kept secret because it is forbidden by his community council. Miguel navigates the social structures of the Amsterdam business world, the politics of the
council, and the plots of competitors bringing this new import to Europe.
</item 16>

<item 17>
Dutch Republic
The Republic of the United Provinces lasted until a series of republican revolutions in 1783–1795 created the Batavian Republic. During this period, republican
forces took several major cities of the Netherlands. After initially fleeing, the monarchist forces came back with British, Austrian, and Prussian troops and
retook the Netherlands. The republican forces fled to France, but then successfully re-invaded alongside the army of the French republic. After the French
Republic became the French Empire under Napoleon, the Batavian Republic was replaced by the Napoleonic Kingdom of Holland.
</item 17>

<item 18>
The Book Thief (film)
The Book Thief is a 2013 World War II war drama film directed by Brian Percival and starring Geoffrey Rush, Emily Watson, and Sophie Nélisse. The film is based
on the 2005 novel The Book Thief by Markus Zusak and adapted by Michael Petroni. The film is about a young girl living with her adoptive German family during
the Nazi era. Taught to read by her kind - hearted foster father, the girl begins ``borrowing ''books and sharing them with the Jewish refugee being sheltered
by her foster parents in their home. The film features a musical score by Oscar - winning composer John Williams.
</item 18>

<item 19>
Dutch language
Until roughly the 16th century, speakers of all the varieties of the West Germanic languages from the mouth of the Rhine to the Alps had been accustomed to
refer to their native speech as Dietsch, (Neder)duyts or some other cognate of theudisk. This let inevitably to confusion since similar terms referred to
different languages. Therefore, in the 16th century, a differentiation took place. Owing to Dutch commercial and colonial rivalry in the 16th and 17th
centuries, the English term came to refer exclusively to the Dutch. A notable exception is Pennsylvania Dutch, which is a West Central German variety called
Deitsch by its speakers. Jersey Dutch, on the other hand, as spoken until the 1950s in New Jersey, is a Dutch-based creole.
</item 19>

<item 20>
Dutch Republic
In 1579 a number of the northern provinces of the Low Countries signed the Union of Utrecht, in which they promised to support each other in their defence
against the Spanish army. This was followed in 1581 by the Act of Abjuration, the declaration of independence of the provinces from Philip II.
</item 20>

<item 21>
Bergen, North Holland
Bergen () is a municipality and a town in the Netherlands, in the province of North Holland. Its North Sea beaches make it a popular destination for tourists.
In 2001, the municipality was formed from a merger of the former municipalities of Egmond, Schoorl, and the smaller community of Bergen proper that had existed
since 1811.
</item 21>

<item 22>
History of Australia
The first known landing in Australia by Europeans was by Dutch navigator Willem Janszoon in 1606. Twenty - nine other Dutch navigators explored the western and
southern coasts in the 17th century, and dubbed the continent New Holland. Macassan trepangers visited Australia's northern coasts after 1720, possibly earlier.
Other European explorers followed until, in 1770, Lieutenant James Cook charted the east coast of Australia for Great Britain and returned with accounts
favouring colonisation at Botany Bay (now in Sydney), New South Wales.
</item 22>

<item 23>
Richard Grelling
Richard Grelling was born in Berlin, at that time the capital of Prussia. He studied law but after finishing his studies worked as a writer and dramatist.
</item 23>

<item 24>
Michel de Klerk
Michel de Klerk (24 November 1884, Amsterdam – 24 November 1923, Amsterdam) was a Dutch architect. Born to a Jewish family, he was one of the founding
architects of the movement Amsterdam School (Expressionist architecture). Early in his career he worked for other architects, including Eduard Cuypers. For a
while, he also employed the Indonesian-born Liem Bwan Tjie, who would later become his country's pioneering proponent of the Amsterdam School and modern
architecture. Of his many outstanding designs, very few have actually been built. One of his finest completed buildings is 'Het Schip' (The Ship) in the
Amsterdam district of Spaarndammerbuurt.
</item 24>

<item 25>
Amsterdam
In the 16th century, the Dutch rebelled against Philip II of Spain and his successors. The main reasons for the uprising were the imposition of new taxes, the
tenth penny, and the religious persecution of Protestants by the newly introduced Inquisition. The revolt escalated into the Eighty Years' War, which ultimately
led to Dutch independence. Strongly pushed by Dutch Revolt leader William the Silent, the Dutch Republic became known for its relative religious tolerance. Jews
from the Iberian Peninsula, Huguenots from France, prosperous merchants and printers from Flanders, and economic and religious refugees from the
Spanish-controlled parts of the Low Countries found safety in Amsterdam. The influx of Flemish printers and the city's intellectual tolerance made Amsterdam a
centre for the European free press.
</item 25>

<item 26>
History of New Zealand
The history of New Zealand dates back at least 700 years to when it was discovered and settled by Polynesians, who developed a distinct Māori culture centred on
kinship links and land. The first European explorer to sight New Zealand was Dutch navigator Abel Tasman on 13 December 1642. The Dutch were also the first
non-natives to explore and chart New Zealand's coastline. Captain James Cook, who reached New Zealand in October 1769 on the first of his three voyages, was the
first European explorer to circumnavigate and map New Zealand. From the late 18th century, the country was regularly visited by explorers and other sailors,
missionaries, traders and adventurers. In 1840 the Treaty of Waitangi was signed between the British Crown and various Māori chiefs, bringing New Zealand into
the British Empire and giving Māori the same rights as British subjects. There was extensive British settlement throughout the rest of the century and into the
early part of the next century. War and the imposition of a European economic and legal system led to most of New Zealand's land passing from Māori to Pākehā
(European) ownership, and most Māori subsequently became impoverished.
</item 26>

<item 27>
Utrecht
The fortified city temporarily fell to the French invasion in 1672 (the Disaster Year); where the French invasion was only stopped west of Utrecht at the Old
Hollandic Waterline. In 1674, only two years after the French left, the centre of Utrecht was struck by a tornado. The halt to building before construction of
flying buttresses in the 15th century now proved to be the undoing of the central section of the cathedral of St Martin church which collapsed; creating the
current Dom square between the tower and choir. In 1713, Utrecht hosted one of the first international peace negotiations when the Treaty of Utrecht settled the
War of the Spanish Succession. Since 1723 Utrecht became the centre of the non-Roman Old Catholic Churches in the world.
</item 27>

<item 28>
British Empire
During his voyage, Cook also visited New Zealand, first discovered by Dutch explorer Abel Tasman in 1642, and claimed the North and South islands for the
British crown in 1769 and 1770 respectively. Initially, interaction between the indigenous Māori population and Europeans was limited to the trading of goods.
European settlement increased through the early decades of the 19th century, with numerous trading stations established, especially in the North. In 1839, the
New Zealand Company announced plans to buy large tracts of land and establish colonies in New Zealand. On 6 February 1840, Captain William Hobson and around 40
Maori chiefs signed the Treaty of Waitangi. This treaty is considered by many to be New Zealand's founding document, but differing interpretations of the Maori
and English versions of the text have meant that it continues to be a source of dispute.
</item 28>

<item 29>
Dutch Republic
In the Union of Utrecht of 20 January 1579, Holland and Zeeland were granted the right to accept only one religion (in practice, Calvinism). Every other
province had the freedom to regulate the religious question as it wished, although the Union stated every person should be free in the choice of personal
religion and that no person should be prosecuted based on religious choice. William of Orange had been a strong supporter of public and personal freedom of
religion and hoped to unite Protestants and Catholics in the new union, and, for him, the Union was a defeat. In practice, Catholic services in all provinces
were quickly forbidden, and the Reformed Church became the "public" or "privileged" church in the Republic.
</item 29>

<item 30>
1939 German ultimatum to Lithuania
In January 1928, after long and difficult negotiations, Germany and Lithuania signed a border treaty, which left Klaipėda on the Lithuanian side. However,
tensions began rising in the 1930s after the Weimar Republic was replaced with Nazi Germany. An especially tense period came in February 1934 when the
Lithuanian government arrested dozens of pro-Nazi activists. In response to these arrests and trials, Germany declared a boycott of Lithuanian agricultural
imports. The boycott caused an economic crisis in Suvalkija (southern Lithuania), where farmers organized violent protests. However, after the plebiscite in
Saar most of the pro-Nazi prisoners received amnesty. In the wake of the amnesties, Lithuanian prestige suffered both abroad and in Klaipėda, allowing Germany
to strengthen its influence in the region.
</item 30>

<item 31>
Huguenots
Barred by the government from settling in New France, Huguenots led by Jessé de Forest, sailed to North America in 1624 and settled instead in the Dutch colony
of New Netherland (later incorporated into New York and New Jersey); as well as Great Britain's colonies, including Nova Scotia. A number of New Amsterdam's
families were of Huguenot origin, often having emigrated as refugees to the Netherlands in the previous century. In 1628 the Huguenots established a
congregation as L'Église française à la Nouvelle-Amsterdam (the French church in New Amsterdam). This parish continues today as L'Eglise du Saint-Esprit, part
of the Episcopal (Anglican) communion, and welcomes Francophone New Yorkers from all over the world. Upon their arrival in New Amsterdam, Huguenots were offered
land directly across from Manhattan on Long Island for a permanent settlement and chose the harbor at the end of Newtown Creek, becoming the first Europeans to
live in Brooklyn, then known as Boschwick, in the neighborhood now known as Bushwick.
</item 31>

<item 32>
Ashkenazi Jews
Historical records show evidence of Jewish communities north of the Alps and Pyrenees as early as the 8th and 9th century. By the 11th century Jewish settlers,
moving from southern European and Middle Eastern centers, appear to have begun to settle in the north, especially along the Rhine, often in response to new
economic opportunities and at the invitation of local Christian rulers. Thus Baldwin V, Count of Flanders, invited Jacob ben Yekutiel and his fellow Jews to
settle in his lands; and soon after the Norman Conquest of England, William the Conqueror likewise extended a welcome to continental Jews to take up residence
there. Bishop Rüdiger Huzmann called on the Jews of Mainz to relocate to Speyer. In all of these decisions, the idea that Jews had the know-how and capacity to
jump-start the economy, improve revenues, and enlarge trade seems to have played a prominent role. Typically Jews relocated close to the markets and churches in
town centres, where, though they came under the authority of both royal and ecclesiastical powers, they were accorded administrative autonomy.
</item 32>

<item 33>
Blumberg
Doggererz mine was reopened and ore extracted once again from 1934 to 1942, the time of the National Socialist German Workers' Party, Nazi Germany. In Nazi
Germany itself and throughout German-occupied Europe the use of Forced labour under German rule during World War II was widespread, and Blumberg has a memorial
honoring these workers as also in Doggererz AG "Zwangsarbeiter" were used as miners.
</item 33>

<item 34>
Dutch Republic
During the Republic, any person who wished to hold public office had to conform to the Reformed Church and take an oath to this effect. The extent to which
different religions or denominations were persecuted depended much on the time period and regional or city leaders. In the beginning, this was especially
focused on Roman Catholics, being the religion of the enemy. In 17th-century Leiden, for instance, people opening their homes to services could be fined 200
guilders (a year's wage for a skilled tradesman) and banned from the city. Throughout this, however, personal freedom of religion existed and was one factor –
along with economic reasons – in causing large immigration of religious refugees from other parts of Europe.
</item 34>

<item 35>
The Night in Lisbon
The Night in Lisbon () is a novel by Erich Maria Remarque published in 1962. It revolves around the plight of two German refugees in the opening months of World
War II. One of the refugees relates their story during the course of a single night in Lisbon in 1942. The story he recounts is mainly a romantic one, and also
contains a lot of action with arrests, escapes and near-misses. The novel is realistic, Remarque was himself a German refugee (although the novel is fictional
and only loosely based on the experience of Remarque's friend, novelist Hans Habe), and provides insight into refugee life in Europe during the early days of
the war. The book completed what was known as Remarque’s "emigre trilogy" along with "Flotsam" and "Arch of Triumph". It was Remarque's last completed work.
</item 35>

<item 36>
Bernhard Lichtenberg
The Blessed Bernhard Lichtenberg (3 December 1875 – 5 November 1943) was a German Roman Catholic priest and theologian, who died while in the custody of forces
of the Third Reich. He has been awarded the title of Righteous among the Nations and has been beatified by the Catholic Church.
</item 36>

<item 37>
Huguenots
After the revocation of the Edict of Nantes, the Dutch Republic received the largest group of Huguenot refugees, an estimated total of 75,000 to 100,000 people.
Amongst them were 200 clergy. Many came from the region of the Cévennes, for instance, the village of Fraissinet-de-Lozère. This was a huge influx as the entire
population of the Dutch Republic amounted to ca. 2 million at that time. Around 1700, it is estimated that nearly 25% of the Amsterdam population was
Huguenot.[citation needed] In 1705, Amsterdam and the area of West Frisia were the first areas to provide full citizens rights to Huguenot immigrants, followed
by the Dutch Republic in 1715. Huguenots intermarried with Dutch from the outset.
</item 37>

<item 38>
Henry William Stiegel
Stiegel was the eldest of six children born to John Frederick and Dorothea Elizabeth Stiegel in the Free Imperial City of Cologne. He immigrated to British
North America in 1750 with his mother and younger brother, Anthony (his father and other siblings had died). The Stiegels sailed on a ship known as the "Nancy",
and arrived in Philadelphia, Pennsylvania on August 31, 1750.
</item 38>

<item 39>
Capital of the Netherlands
Although the proper legal status of Amsterdam as capital of the Netherlands is of recent date, the city has been uniformly recognised as capital ever since
1814. This is partly because it is a Royal City, used not only for the inauguration of kings, but also for royal weddings (note though that royal burials take
place in Delft), and also because of its dominant position in Dutch history. From the end of the 16th century the city grew rapidly to become the largest and
most powerful city in the Netherlands and the main centre of trade, commerce, finance and culture.
</item 39>

<item 40>
The Book Thief (film)
The Book Thief Theatrical release poster Directed by Brian Percival Produced by Karen Rosenfelt Ken Blancato Screenplay by Michael Petroni Trudy White (novel)
Based on The Book Thief by Markus Zusak Starring Geoffrey Rush Emily Watson Sophie Nélisse Narrated by Roger Allam Music by John Williams Cinematography Florian
Ballhaus Edited by John Wilson Production company Fox 2000 Pictures Sunswept Entertainment Studio Babelsberg TSG Entertainment Distributed by 20th Century Fox
Release date October 3, 2013 (2013 - 10 - 03) (Mill Valley Film Festival) November 27, 2013 (2013 - 11 - 27) (United States) Running time 130 minutes Country
United States Germany Language English German Budget $19 million Box office $76.6 million
</item 40>

<item 41>
The Messenger (Zusak novel)
The Messenger is a 2002 Novel by Markus Zusak, and winner of the 2003 Children's Book Council of Australia Book of the Year Award.
</item 41>

<item 42>
Kornelis Heiko Miskotte
Kornelis Heiko Miskotte (September 23, 1894 in Utrecht – August 31, 1976 in Voorst) was a Dutch Protestant theologian and a representative of dialectical
theology.
</item 42>

<item 43>
New Netherland
who had been dispatched to secure the valley. Many Dutch settlers were sold into slavery in Virginia on Carr's orders, and an entire Mennonite settlement was
wiped out, led by Pieter Corneliszoon Plockhoy near modern Lewes, Delaware. The 1667 Treaty of Breda ended the Second Anglo - Dutch War; the Dutch did not press
their claims on New Netherland, and the status quo was maintained, with the Dutch occupying Suriname and the nutmeg island of Run.
</item 43>

<item 44>
Huguenots
The ties between Huguenots and the Dutch Republic's military and political leadership, the House of Orange-Nassau, which existed since the early days of the
Dutch Revolt, helped support the many early settlements of Huguenots in the Dutch Republic's colonies. They settled at the Cape of Good Hope in South Africa and
New Netherland in North America.
</item 44>

<item 45>
Willem Janszoon
On 18 November 1605, the Duyfken sailed from Bantam to the coast of western New Guinea. After that, Janszoon crossed the eastern end of the Arafura Sea into the
Gulf of Carpentaria, without being aware of the existence of Torres Strait. The Duyfken was actually in Torres Strait in February 1606, a few months before
Spanish explorer Luís Vaz de Torres sailed through it. On 26 February 1606, Janzoon made landfall at the Pennefather River on the western shore of Cape York in
Queensland, near what is now the town of Weipa. This is the first recorded European landfall on the Australian continent. Janszoon proceeded to chart some 320
km (200 mi) of the coastline, which he thought was a southerly extension of New Guinea.
</item 45>

<item 46>
Hans Münstermann
Hans Münstermann (born 1947 in Arnhem) is a Dutch novelist, writer of almost a dozen novels. About half of them form a generational novel sequence that follows
the life of a baby boomer named Andreas Klein, the son of a Dutch mother and a German man. His 2006 novel, "De Bekoring", the fifth in that series, won the AKO
Literatuurprijs in 2006; the sixth, "Ik kom je halen als het zomer is", was published in 2010. Münstermann has a doctorate in theatrical studies and has worked
at an academy in Maastricht since the 1980s, and from 1990 to 1995 he was a coordinator in actor training. He has also written a number of novels together with
Jacques Hendrikx, under the pseudonym Jan Tetteroo.
</item 46>

<item 47>
Dutch language
In the United States, an almost extinct dialect of Dutch, Jersey Dutch, spoken by descendants of 17th-century Dutch settlers in Bergen and Passaic counties, was
still spoken as late as 1921. Other Dutch-based creole languages once spoken in the Americas include Mohawk Dutch (in Albany, New York), Berbice (in Guyana),
Skepi (in Essequibo, Guyana) and Negerhollands (in the United States Virgin Islands). Pennsylvania Dutch is not a member of the set of Dutch dialects and is
less misleadingly called Pennsylvania German.
</item 47>

<item 48>
Livinus
The legend goes that Livinus was born from Irish nobility. Upon studies in England, where he visited Saint Augustine of Canterbury, he returned to Ireland. He
later went on a "peregrinatio Domini" and left Ireland for Ghent (Belgium) and Zeeland (Netherlands) where he preached. During one of his sermons, Livinus was
attacked in the village of Esse, near Geraardsbergen by a group of pagans who cut off his tongue and head.
</item 48>

<item 49>
New York City
Throughout its history, the city has been a major port of entry for immigrants into the United States; more than 12 million European immigrants were received at
Ellis Island between 1892 and 1924. The term "melting pot" was first coined to describe densely populated immigrant neighborhoods on the Lower East Side. By
1900, Germans constituted the largest immigrant group, followed by the Irish, Jews, and Italians. In 1940, whites represented 92% of the city's population.
</item 49>

<item 50>
Philadelphia
Europeans came to the Delaware Valley in the early 17th century, with the first settlements founded by the Dutch, who in 1623 built Fort Nassau on the Delaware
River opposite the Schuylkill River in what is now Brooklawn, New Jersey. The Dutch considered the entire Delaware River valley to be part of their New
Netherland colony. In 1638, Swedish settlers led by renegade Dutch established the colony of New Sweden at Fort Christina (present day Wilmington, Delaware) and
quickly spread out in the valley. In 1644, New Sweden supported the Susquehannocks in their military defeat of the English colony of Maryland. In 1648, the
Dutch built Fort Beversreede on the west bank of the Delaware, south of the Schuylkill near the present-day Eastwick section of Philadelphia, to reassert their
dominion over the area. The Swedes responded by building Fort Nya Korsholm, named New Korsholm after a town that is now in Finland.
</item 50>
=== END ITEM id=bd235f5cfa209fc3 ===
