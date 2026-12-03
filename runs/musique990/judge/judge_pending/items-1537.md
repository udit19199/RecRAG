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

=== ITEM id=09b3a19e94f6d16e ===
Gold sentences and facts:
Sentence 0: Bernd Hüttemann (born December 8, 1970 in Paderborn) is Vice President of the European Movement International and Secretary General of the European Movement Germany.
  Fact 0.0: Bernd Hüttemann was born on December 8, 1970 in Paderborn.
  Fact 0.1: Bernd Hüttemann is Vice President of the European Movement International.
  Fact 0.2: Bernd Hüttemann is Secretary General of the European Movement Germany.
Sentence 1: The European Movement International is a lobbying association that coordinates the efforts of associations and national councils with the goal of promoting European integration, and disseminating information about it.
  Fact 1.0: The European Movement International is a lobbying association.
  Fact 1.1: The European Movement International coordinates the efforts of associations and national councils.
  Fact 1.2: The European Movement International has the goal of promoting European integration.
  Fact 1.3: The European Movement International disseminates information about European integration.

Retrieved items:
<item 1>
Bernd Hüttemann
Bernd Hüttemann (born December 8, 1970 in Paderborn) is Vice President of the European Movement International and Secretary General of the European Movement
Germany.
</item 1>

<item 2>
Germany
The German government sees development policy as a joint responsibility of the international community. It was the world's third biggest aid donor in 2009 after
the United States and France.In 1999, Chancellor Gerhard Schröder's government defined a new basis for German foreign policy by taking part in the NATO
decisions surrounding the Kosovo War and by sending German troops into combat for the first time since 1945. The governments of Germany and the United States
are close political allies. Cultural ties and economic interests have crafted a bond between the two countries resulting in Atlanticism.
</item 2>

<item 3>
Green
In the 1980s green became the color of a number of new European political parties organized around an agenda of environmentalism. Green was chosen for its
association with nature, health, and growth. The largest green party in Europe is Alliance '90/The Greens (German: Bündnis 90/Die Grünen) in Germany, which was
formed in 1993 from the merger of the German Green Party, founded in West Germany in 1980, and Alliance 90, founded during the Revolution of 1989–1990 in East
Germany. In the 2009 federal elections, the party won 10.7% of the votes and 68 out of 622 seats in the Bundestag.
</item 3>

<item 4>
European Rapid Operational Force
The European Rapid Operational Force (EUROFOR) was a multinational rapid reaction force composed of forces from four states of the European Union: Italy,
France, Portugal and Spain. It had a permanent staff capable of commanding operations, involving commitments of up to a Light Division in size. Eurofor was
formed in May 1995 in Lisbon, and was answerable to the Western European Union (WEU) directly. It was tasked with performing Petersberg tasks, including
humanitarian, peacekeeping and peace enforcement missions. With the merger of several WEU elements into the European Union, Eurofor had by and large become part
of the Common Security and Defence Policy. It was eventually transformed into an EU Battlegroup and was on standby from 1 July until 31 December 2011. On 2 July
2012, Eurofor was dissolved.
</item 4>

<item 5>
Germans
Pan-Germanism's origins began in the early 19th century following the Napoleonic Wars. The wars launched a new movement that was born in France itself during
the French Revolution. Nationalism during the 19th century threatened the old aristocratic regimes. Many ethnic groups of Central and Eastern Europe had been
divided for centuries, ruled over by the old Monarchies of the Romanovs and the Habsburgs. Germans, for the most part, had been a loose and disunited people
since the Reformation when the Holy Roman Empire was shattered into a patchwork of states. The new German nationalists, mostly young reformers such as Johann
Tillmann of East Prussia, sought to unite all the German-speaking and ethnic-German (Volksdeutsche) people.
</item 5>

<item 6>
European Central Bank
The primary objective of the European Central Bank, as mandated in Article 2 of the Statute of the ECB, is to maintain price stability within the Eurozone. The
basic tasks, as defined in Article 3 of the Statute, are to define and implement the monetary policy for the Eurozone, to conduct foreign exchange operations,
to take care of the foreign reserves of the European System of Central Banks and operation of the financial market infrastructure under the TARGET2 payments
system and the technical platform (currently being developed) for settlement of securities in Europe (TARGET2 Securities). The ECB has, under Article 16 of its
Statute, the exclusive right to authorise the issuance of euro banknotes. Member states can issue euro coins, but the amount must be authorised by the ECB
beforehand.
</item 6>

<item 7>
European Space Operations Centre
The European Space Operations Centre (ESOC) serves as the main mission control centre for the European Space Agency (ESA) and is located in Darmstadt, Germany.
ESOC's primary function is the operation of unmanned spacecraft on behalf of ESA and the launch and early orbit phases (LEOP) of ESA and third-party missions.
The Centre is also responsible for a range of operations-related activities within ESA and in cooperation with ESA's industry and international partners,
including ground systems engineering, software development, flight dynamics and navigation, development of mission control tools and techniques and space debris
studies.
</item 7>

<item 8>
Friedrich Ebert Foundation
The Friedrich Ebert Foundation ("German: Friedrich-Ebert-Stiftung; Abbreviation: FES") is a German political foundation associated with the Social Democratic
Party of Germany (SPD), yet independent of it. Established in 1925 as the political legacy of Friedrich Ebert, Germany's first democratically elected President,
it is the largest and oldest of the German party-associated foundations. It is headquartered in Bonn and Berlin, and has offices and projects in over 100
countries. It is Germany's oldest organisation to promote democracy, political education, and promote students of outstanding intellectual abilities and
personality.
</item 8>

<item 9>
European Movement International
The European Movement International is a lobbying association that coordinates the efforts of associations and national councils with the goal of promoting
European integration, and disseminating information about it.
</item 9>

<item 10>
Germany
Germany has a network of 227 diplomatic missions abroad and maintains relations with more than 190 countries. As of 2011, Germany is the largest contributor to
the budget of the European Union (providing 20%) and the third largest contributor to the UN (providing 8%). Germany is a member of NATO, the OECD, the G8, the
G20, the World Bank and the IMF. It has played an influential role in the European Union since its inception and has maintained a strong alliance with France
and all neighbouring countries since 1990. Germany promotes the creation of a more unified European political, economic and security apparatus.The development
policy of Germany is an independent area of foreign policy. It is formulated by the Federal Ministry for Economic Cooperation and Development and carried out by
the implementing organisations. The German government sees development policy as a joint responsibility of the international community.
</item 10>
=== END ITEM id=09b3a19e94f6d16e ===

=== ITEM id=b993ce6d72b898a4 ===
Gold sentences and facts:
Sentence 0: Alcohol may be sold between the hours of 5am and 1am each day of the week. On New Year's Day, alcohol may be sold until 2 a.m.
  Fact 0.0: Alcohol may be sold between 5am and 1am each day of the week.
  Fact 0.1: On New Year's Day, alcohol may be sold until 2 a.m.
Sentence 1: The Handmaid's Tale is a dystopian novel by Canadian author Margaret Atwood. The book was originally published in 1985. Set in a near - future New England, in a totalitarian, Christian theonomy that has overthrown the United States government. The novel focuses on the journey of the handmaid Offred. Her name derives from the possessive form ``of Fred ''; handmaids are forbidden to use their birth names and must echo the male, or master, for whom they serve.
  Fact 1.0: The Handmaid's Tale is a dystopian novel.
  Fact 1.1: The Handmaid's Tale is written by Canadian author Margaret Atwood.
  Fact 1.2: The Handmaid's Tale was originally published in 1985.
  Fact 1.3: The Handmaid's Tale is set in a near-future New England.
  Fact 1.4: The Handmaid's Tale is set in a totalitarian, Christian theonomy that has overthrown the United States government.
  Fact 1.5: The Handmaid's Tale focuses on the journey of the handmaid Offred.
  Fact 1.6: The name Offred derives from the possessive form 'of Fred'.
  Fact 1.7: Handmaids are forbidden to use their birth names.
  Fact 1.8: Handmaids must echo the male, or master, for whom they serve.
Sentence 2: The states of New England have a combined area of 71,991.8 square miles (186,458 km), making the region slightly larger than the state of Washington and larger than England. Maine alone constitutes nearly one - half of the total area of New England, yet is only the 39th - largest state, slightly smaller than Indiana. The remaining states are among the smallest in the U.S., including the smallest state -- Rhode Island.
  Fact 2.0: The states of New England have a combined area of 71,991.8 square miles (186,458 km).
  Fact 2.1: New England is slightly larger than the state of Washington.
  Fact 2.2: New England is larger than England.
  Fact 2.3: Maine alone constitutes nearly one-half of the total area of New England.
  Fact 2.4: Maine is only the 39th-largest state.
  Fact 2.5: Maine is slightly smaller than Indiana.
  Fact 2.6: The remaining New England states are among the smallest in the U.S.
  Fact 2.7: Rhode Island is the smallest state.

Retrieved items:
<item 1>
The Handmaid's Tale
The Handmaid's Tale is a dystopian novel by Canadian author Margaret Atwood, originally published in 1985. It is set in a near - future New England, in a
totalitarian state resembling a theonomy, which has overthrown the United States government. The novel focuses on the journey of the handmaid Offred. Her name
derives from the possessive form ``of Fred ''; handmaids are forbidden to use their birth names and must echo the male, or master, whom they serve.
</item 1>

<item 2>
The Handmaid's Tale
The Handmaid's Tale is a dystopian novel by Canadian author Margaret Atwood. The book was originally published in 1985. Set in a near - future New England, in a
totalitarian, Christian theonomy that has overthrown the United States government. The novel focuses on the journey of the handmaid Offred. Her name derives
from the possessive form ``of Fred ''; handmaids are forbidden to use their birth names and must echo the male, or master, whom they serve.
</item 2>

<item 3>
The Handmaid's Tale
The Handmaid's Tale is a dystopian novel by Canadian author Margaret Atwood. The book was originally published in 1985. Set in a near - future New England, in a
totalitarian, Christian theonomy that has overthrown the United States government. The novel is based around the journey of the handmaid Offred, an emphasis on
the possessive form ``of Fred, ''as handmaids are forbidden to use their birth names and must echo the male, or master, for whom they serve.
</item 3>

<item 4>
The Handmaid's Tale (TV series)
In the near future, fertility rates collapse as a result of sexually transmitted diseases and environmental pollution. With this chaos in place, the
totalitarian, Christian theonomic government of ``Gilead ''establishes rule in the former United States in the aftermath of a civil war. Society is organized by
power - hungry leaders along a new, militarized, hierarchical regime of fanaticism and newly created social classes, in which women are brutally subjugated, and
by law are not allowed to work, own property, handle money, or read. Worldwide infertility has resulted in the conscription of the few remaining fertile women
in Gilead, called handmaids, according to an`` extremist interpretation'' of a Biblical account. They are assigned to the homes of the ruling elite, where they
must submit to ritualized rape with their male masters in order to become pregnant and bear children for those men and their wives.
</item 4>

<item 5>
The Handmaid's Tale
The Handmaid's Tale is set in the Republic of Gilead, a theonomic military dictatorship formed within the borders of what was formerly the United States of
America.
</item 5>

<item 6>
The Handmaid's Tale
The Handmaid's Tale is a dystopian novel by Canadian author Margaret Atwood. The book was originally published in 1985. Set in a near - future New England, in a
totalitarian, Christian theonomy that has overthrown the United States government. The novel focuses on the journey of the handmaid Offred. Her name derives
from the possessive form ``of Fred ''; handmaids are forbidden to use their birth names and must echo the male, or master, for whom they serve.
</item 6>

<item 7>
The Handmaid's Tale (TV series)
The Handmaid's Tale Genre Drama Dystopian fiction Created by Bruce Miller Based on The Handmaid's Tale by Margaret Atwood Starring Elisabeth Moss Joseph Fiennes
Yvonne Strahovski Alexis Bledel Madeline Brewer Ann Dowd O.T. Fagbenle Max Minghella Samira Wiley Amanda Brugel Composer (s) Adam Taylor Country of origin
United States Original language (s) English No. of seasons No. of episodes 23 (list of episodes) Production Executive producer (s) Bruce Miller Warren
Littlefield Reed Morano Daniel Wilson Fran Sears Ilene Chaiken Producer (s) Margaret Atwood Elisabeth Moss Production location (s) Toronto, Ontario Hamilton,
Ontario Cambridge, Ontario Vaughan, Ontario Running time 47 -- 63 minutes Production company (s) Daniel Wilson Productions, Inc. The Littlefield Company White
Oak Pictures MGM Television Release Original network Hulu Original release April 26, 2017 (2017 - 04 - 26) -- present (present) External links Website
</item 7>

<item 8>
Alcohol laws of Maine
Alcohol may be sold between the hours of 5am and 1am each day of the week. On New Year's Day, alcohol may be sold until 2 a.m.
</item 8>

<item 9>
The Handmaid's Tale
The Handmaid's Tale is a 1985 dystopian novel by Canadian author Margaret Atwood. Set in a near - future New England, in a totalitarian, Christian theonomy that
has overthrown the United States government, the novel explores themes of women in subjugation and the various means by which they gain individualism and
independence. The novel's title echoes the component parts of Geoffrey Chaucer's The Canterbury Tales, which is a series of connected stories (``The Merchant's
Tale '',`` The Parson's Tale'', etc.).
</item 9>

<item 10>
The Handmaid's Tale (TV series)
June Osborne, renamed Offred (Elisabeth Moss), is the Handmaid assigned to the home of the Gileadan Commander Fred Waterford (Joseph Fiennes) and his wife
Serena Joy (Yvonne Strahovski). Offred is subject to strict rules and constant scrutiny; an improper word or deed on her part can lead to brutal punishment.
Offred, who is named after her male master like all Handmaids, can remember the ``time before '', when she was married and had a daughter, a job, a bank
account, and her own name and identity, but all she can safely do now is follow the rules of Gilead in hopes that she can someday live free again and be
reunited with her daughter. The Waterfords, key players in the rise of Gilead, have their own conflicts with the realities of the society they have helped
create.
</item 10>
=== END ITEM id=b993ce6d72b898a4 ===

=== ITEM id=e2898cf32d5de94b ===
Gold sentences and facts:
Sentence 0: The Park lies within Świętokrzyskie Voivodeship, in Kielce County (Gmina Bieliny, Gmina Daleszyce, Gmina Górno, Gmina Łagów, Gmina Pierzchnica, Gmina Raków).
  Fact 0.0: The Park lies within Świętokrzyskie Voivodeship.
  Fact 0.1: The Park lies in Kielce County.
  Fact 0.2: The Park lies in Gmina Bieliny, Gmina Daleszyce, Gmina Górno, Gmina Łagów, Gmina Pierzchnica and Gmina Raków.
Sentence 1: Bieliny is a village in Kielce County, Świętokrzyskie Voivodeship, in south-central Poland. It is the seat of the gmina (administrative district) called Gmina Bieliny. It lies approximately east of the regional capital Kielce.
  Fact 1.0: Bieliny is a village in Kielce County.
  Fact 1.1: Bieliny is in Świętokrzyskie Voivodeship.
  Fact 1.2: Bieliny is in south-central Poland.
  Fact 1.3: Bieliny is the seat of the gmina (administrative district) called Gmina Bieliny.
  Fact 1.4: Bieliny lies approximately east of the regional capital Kielce.

Retrieved items:
<item 1>
Gmina Bełchatów
Gmina Bełchatów is a rural gmina (administrative district) in Bełchatów County, Łódź Voivodeship, in central Poland. Its seat is the town of Bełchatów, although
the town is not part of the territory of the gmina.
</item 1>

<item 2>
Wilczyce, Świętokrzyskie Voivodeship
Wilczyce is a village in Sandomierz County, Świętokrzyskie Voivodeship, in south-central Poland. It is the seat of the gmina (administrative district) called
Gmina Wilczyce. It lies approximately north-west of Sandomierz and east of the regional capital Kielce.
</item 2>

<item 3>
Bieliny, Świętokrzyskie Voivodeship
Bieliny is a village in Kielce County, Świętokrzyskie Voivodeship, in south-central Poland. It is the seat of the gmina (administrative district) called Gmina
Bieliny. It lies approximately east of the regional capital Kielce.
</item 3>

<item 4>
Szelment
Szelment is a settlement in the administrative district of Gmina Szypliszki, within Suwałki County, Podlaskie Voivodeship, in north-eastern Poland, close to the
border with Lithuania. Szelment is located 15 km north of Suwałki. It is also home to a 1000m cable car line, the second-longest in Poland. It is located 6.0 km
from the nearest city in Lithuania, Salaperaugis.
</item 4>

<item 5>
Cisów-Orłowiny Landscape Park
The Park lies within Świętokrzyskie Voivodeship, in Kielce County (Gmina Bieliny, Gmina Daleszyce, Gmina Górno, Gmina Łagów, Gmina Pierzchnica, Gmina Raków).
</item 5>

<item 6>
Beszyce
Beszyce is a village in the administrative district of Gmina Koprzywnica, within Sandomierz County, Świętokrzyskie Voivodeship, in south-central Poland. It lies
approximately west of Koprzywnica, south-west of Sandomierz, and south-east of the regional capital Kielce.
</item 6>

<item 7>
Brzechów
Brzechów is a village in the administrative district of Gmina Daleszyce, within Kielce County, Świętokrzyskie Voivodeship, in south-central Poland. It lies
approximately north-west of Daleszyce and east of south-east of the regional capital Kielce.
</item 7>

<item 8>
Białystok
Białystok, like other major cities in Poland, is a city county (). The Legislative power in the city is vested in the unicameral Białystok City Council (),
which has 28 members. Council members are elected directly every four years, one of whom is the mayor, or President of Białystok (). Like most legislative
bodies, the City Council divides itself into committees which have the oversight of various functions of the city government. Bills passed by a simple majority
are sent to the mayor, who may sign them into law. If the mayor vetoes a bill, the Council has 30 days to override the veto by a two-thirds majority vote. The
current President of Białystok, elected for his first term in 2006, is Tadeusz Truskolaski won the elections as the Civic Platform's candidate, however, he has
no official connection with the party. In the first round of the elections he received 49% of the votes (42,889 votes altogether). In the later runoff he
defeated his rival candidate Marek Kozlowski from Law and Justice (), receiving 67% of the votes cast (53,018 votes).
</item 8>

<item 9>
Gmina Bobrowniki, Silesian Voivodeship
Gmina Bobrowniki is a rural gmina (administrative district) in Będzin County, Silesian Voivodeship, in southern Poland. Its seat is the village of Bobrowniki,
which lies approximately north-west of Będzin and north of the regional capital Katowice.
</item 9>

<item 10>
Bibice
Bibice is a village in the administrative district of Gmina Zielonki, within Kraków County, Lesser Poland Voivodeship, in southern Poland. It lies approximately
north of the regional capital Kraków.
</item 10>

<item 11>
Bülach District
Bülach District ("Bezirk Bülach") is one of 12 districts of the Canton of Zürich in Switzerland, with some 117,000 inhabitants the third largest in the canton.
Its administrative capital is Bülach, the largest municipality is Kloten, the location of Zurich Airport. It includes the Rafzerfeld north of the Rhine, with
Rafz, Wil, Hüntwangen and Wasterkingen.
</item 11>

<item 12>
Kolonia Wola Szydłowiecka
Kolonia Wola Szydłowiecka is a village in the administrative district of Gmina Bolimów, within Skierniewice County, Łódź Voivodeship, in central Poland. It lies
approximately east of Bolimów, north-east of Skierniewice, and north-east of the regional capital Łódź.
</item 12>

<item 13>
Gmina Brzeziny, Łódź Voivodeship
Gmina Brzeziny is a rural gmina (administrative district) in Brzeziny County, Łódź Voivodeship, in central Poland. Its seat is the town of Brzeziny, although
the town is not part of the territory of the gmina.
</item 13>

<item 14>
Gmina Bystra-Sidzina
Gmina Bystra-Sidzina is a rural gmina (administrative district) in Sucha County, Lesser Poland Voivodeship, in southern Poland. Its seat is the village of
Bystra; it also contains the village of Sidzina.
</item 14>

<item 15>
Biłgoraj County
Biłgoraj County () is a unit of territorial administration and local government (powiat) in Lublin Voivodeship, eastern Poland. It was established on January 1,
1999, as a result of the Polish local government reforms passed in 1998. Its administrative seat and largest town is Biłgoraj, which lies south of the regional
capital Lublin. The county contains three other towns: Tarnogród, lying south of Biłgoraj, Józefów, lying east of Biłgoraj, and Frampol, north of Biłgoraj.
</item 15>

<item 16>
Gmina Waśniów
Gmina Waśniów is a rural gmina (administrative district) in Ostrowiec County, Świętokrzyskie Voivodeship, in south-central Poland. Its seat is the village of
Waśniów, which lies approximately west of Ostrowiec Świętokrzyski and east of the regional capital Kielce.
</item 16>

<item 17>
Wojciechowice, Opatów County
Wojciechowice is a village in Opatów County, Świętokrzyskie Voivodeship, in south-central Poland. It is the seat of the gmina (administrative district) called
Gmina Wojciechowice. It lies approximately east of Opatów and east of the regional capital Kielce.
</item 17>

<item 18>
Bondary
Bondary is a village in the administrative district of Gmina Michałowo, within Białystok County, Podlaskie Voivodeship, in north-eastern Poland, close to the
border with Belarus. It lies approximately south-east of Michałowo and south-east of the regional capital Białystok.
</item 18>

<item 19>
Świecie County
Świecie County () is a unit of territorial administration and local government (powiat) in Kuyavian-Pomeranian Voivodeship, north-central Poland. It came into
being on January 1, 1999, as a result of the Polish local government reforms passed in 1998. Its administrative seat and largest town is Świecie, which lies
north of Toruń and north-east of Bydgoszcz. The only other town in the county is Nowe, lying north-east of Świecie.
</item 19>

<item 20>
Gmina Ujsoły
Gmina Ujsoły is a rural gmina (administrative district) in Żywiec County, Silesian Voivodeship, in southern Poland, on the Slovak border. Its seat is the
village of Ujsoły, which lies approximately south of Żywiec and south of the regional capital Katowice.
</item 20>
=== END ITEM id=e2898cf32d5de94b ===

=== ITEM id=d8d23f6e78af1d5f ===
Gold sentences and facts:
Sentence 0: President McKinley signed a joint Congressional resolution demanding Spanish withdrawal and authorizing the President to use military force to help Cuba gain independence on April 20, 1898.. In response, Spain severed diplomatic relations with the United States on April 21. On the same day, the U.S. Navy began a blockade of Cuba. On April 23, Spain stated that it would declare war if the US forces invaded its territory. On April 25, the U.S. Congress declared that a state of war between the U.S. and Spain had de facto existed since April 21, the day the blockade of Cuba had begun. The United States sent an ultimatum to Spain demanding that it surrender control of Cuba, but due to Spain not replying soon enough, the United States had assumed Spain had ignored the ultimatum and continued to occupy Cuba.
  Fact 0.0: President McKinley signed a joint Congressional resolution on April 20, 1898.
  Fact 0.1: The joint Congressional resolution demanded Spanish withdrawal.
  Fact 0.2: The joint Congressional resolution authorized the President to use military force to help Cuba gain independence.
  Fact 0.3: Spain severed diplomatic relations with the United States on April 21.
  Fact 0.4: On April 21, the U.S. Navy began a blockade of Cuba.
  Fact 0.5: On April 23, Spain stated that it would declare war if the US forces invaded its territory.
  Fact 0.6: On April 25, the U.S. Congress declared that a state of war between the U.S. and Spain had de facto existed since April 21.
  Fact 0.7: The de facto state of war dated from the day the blockade of Cuba had begun.
  Fact 0.8: The United States sent an ultimatum to Spain demanding that it surrender control of Cuba.
  Fact 0.9: Because Spain did not reply soon enough, the United States assumed Spain had ignored the ultimatum.
  Fact 0.10: The United States continued to occupy Cuba.
Sentence 1: Glumpers is a CG animated television series by Motion Pictures, S.A.(Spain) co-produced with Televisió de Catalunya. The series currently consists of one season, which has 104 episodes of 2 minutes each.
  Fact 1.0: Glumpers is a CG animated television series by Motion Pictures, S.A. (Spain).
  Fact 1.1: Glumpers was co-produced with Televisió de Catalunya.
  Fact 1.2: The Glumpers series currently consists of one season.
  Fact 1.3: The season of Glumpers has 104 episodes.
  Fact 1.4: Each Glumpers episode is 2 minutes long.

Retrieved items:
<item 1>
Military history of the United States during World War II
Following the attack on Pearl Harbor, President Roosevelt officially pronounced 7 December 1941, as ``a date which will live in infamy ''and asked for a
declaration of war on Japan before a joint session of Congress on 8 December 1941. The motion passed with only one vote against it, in both chambers. Just three
days later, on 11 December 1941 Adolf Hitler declared war on the United States, and had already remarked on the evening of the date of the Japanese attack
that`` We ca n't lose the war at all. We now have an ally which has never been conquered in 3,000 years''.
</item 1>

<item 2>
United States Coast Guard
On 25 November 2002, the Homeland Security Act was signed into law by U.S. President George W. Bush, designating the Coast Guard to be placed under the U.S.
Department of Homeland Security. The transfer of administrative control from the U.S. Department of Transportation to the U.S. Department of Homeland Security
was completed the following year, on 1 March 2003.
</item 2>

<item 3>
Separation of powers under the United States Constitution
The president is the civilian Commander in Chief of the Army and Navy of the United States. He has the authority to command them to take appropriate military
action in the event of a sudden crisis. However, only the Congress is explicitly granted the power to declare war per se, as well as to raise, fund and maintain
the armed forces. Congress also has the duty and authority to prescribe the laws and regulations under which the armed forces operate, such as the Uniform Code
of Military Justice, and requires that all Generals and Admirals appointed by the president be confirmed by a majority vote of the Senate before they can assume
their office.
</item 3>

<item 4>
George Stephanopoulos
George Stephanopoulos Senior Advisor to the President In office June 7, 1993 -- December 10, 1996 President Bill Clinton Preceded by Bruce Lindsey Succeeded by
Sidney Blumenthal White House Director of Communications In office January 20, 1993 -- June 7, 1993 President Bill Clinton Preceded by Margaret Tutwiler
Succeeded by Mark Gearan Personal details George Robert Stephanopoulos (1961 - 02 - 10) February 10, 1961 (age 57) Fall River, Massachusetts, U.S. Political
party Democratic Spouse (s) Alexandra Wentworth (m. 2001) Children Education Columbia University (BA) Balliol College, Oxford (MA) Website Official website
</item 4>

<item 5>
Twenty-fifth Amendment to the United States Constitution
On July 21, 2007, President Bush again invoked Section 3 in response to having to undergo a colonoscopy, temporarily transferring his powers to Vice President
Cheney. President Bush invoked Section 3 at 7: 16 a.m. EDT. He reclaimed his powers at 9: 21 a.m. EDT. As happened in 2002, Bush specifically cited Section 3
when he transferred the Presidential powers to the Vice President and when he reclaimed those powers.
</item 5>

<item 6>
Military history of the United States
The Persian Gulf War was a conflict between Iraq and a coalition force of 34 nations led by the United States. The lead up to the war began with the Iraqi
invasion of Kuwait in August 1990 which was met with immediate economic sanctions by the United Nations against Iraq. The coalition commenced hostilities in
January 1991, resulting in a decisive victory for the U.S. led coalition forces, which drove Iraqi forces out of Kuwait with minimal coalition deaths. Despite
the low death toll, over 180,000 US veterans would later be classified as "permanently disabled" according to the US Department of Veterans Affairs (see Gulf
War Syndrome). The main battles were aerial and ground combat within Iraq, Kuwait and bordering areas of Saudi Arabia. Land combat did not expand outside of the
immediate Iraq/Kuwait/Saudi border region, although the coalition bombed cities and strategic targets across Iraq, and Iraq fired missiles on Israeli and Saudi
cities.
</item 6>

<item 7>
Dwight D. Eisenhower
In late 1954, Gen. J. Lawton Collins was made ambassador to "Free Vietnam" (the term South Vietnam came into use in 1955), effectively elevating the country to
sovereign status. Collins' instructions were to support the leader Ngo Dinh Diem in subverting communism, by helping him to build an army and wage a military
campaign. In February 1955, Eisenhower dispatched the first American soldiers to Vietnam as military advisors to Diem's army. After Diem announced the formation
of the Republic of Vietnam (RVN, commonly known as South Vietnam) in October, Eisenhower immediately recognized the new state and offered military, economic,
and technical assistance.
</item 7>

<item 8>
111th United States Congress
The One Hundred Eleventh United States Congress was a meeting of the legislative branch of the United States federal government from January 3, 2009, until
January 3, 2011. It began during the last two weeks of the George W. Bush administration, with the remainder spanning the first two years of Barack Obama's
presidency. It was composed of the Senate and the House of Representatives. The apportionment of seats in the House was based on the 2000 U.S. Census. In the
November 4, 2008, elections, the Democratic Party increased its majorities in both chambers, giving President Obama a Democratic majority in the legislature for
the first two years of his presidency. A new delegate seat was created for the Northern Mariana Islands. The 111th Congress had the most experienced members in
history: at the start of the 111th Congress, the average member of the House had served 10.3 years, while the average Senator had served 13.4 years. This
Congress has been considered one of the most productive Congresses in history in terms of legislation passed since the 89th Congress, during Lyndon B. Johnson's
Great Society.
</item 8>

<item 9>
Gone with the Wind (film)
Cinematographer Lee Garmes began the production, but on March 11, 1939 -- after a month of shooting footage that Selznick and his associates regarded as ``too
dark ''-- was replaced with Ernest Haller, working with Technicolor cinematographer Ray Rennahan. Garmes completed the first third of the film -- mostly
everything prior to Melanie having the baby -- but did not receive a credit. Most of the filming was done on`` the back forty'' of Selznick International with
all the location scenes being photographed in California, mostly in Los Angeles County or neighboring Ventura County. Tara, the fictional Southern plantation
house, existed only as a plywood and papier - mâché facade built on the Selznick studio lot. For the burning of Atlanta, new false facades were built in front
of the Selznick backlot's many old abandoned sets, and Selznick himself operated the controls for the explosives that burned them down. Sources at the time put
the estimated production costs at $3.85 million, making it the second most expensive film made up to that point, with only Ben - Hur (1925) having cost more.
</item 9>

<item 10>
Declaration of war by the United States
For the United States, Article One, Section Eight of the Constitution says ``Congress shall have power to... declare War ''. However, that passage provides no
specific format for what form legislation must have in order to be considered a`` declaration of war'' nor does the Constitution itself use this term. In the
courts, the United States Court of Appeals for the First Circuit, in Doe v. Bush, said: ``(T) he text of the October Resolution itself spells out justifications
for a war and frames itself as an 'authorization' of such a war. ''in effect saying an authorization suffices for declaration and what some may view as a formal
Congressional`` Declaration of War'' was not required by the Constitution.
</item 10>

<item 11>
Declaration of war by the United States
The last time the United States declared war on any nation was in 1942, when war was declared against Axis - allied Hungary, Bulgaria, and Romania, because
President Franklin Roosevelt thought it was improper to engage in hostilities against a country without a declaration of war. Since then, every American
president has used military force without a declaration of war.
</item 11>

<item 12>
Iraq War
The Iraq War was a protracted armed conflict that began in 2003 with the invasion of Iraq by a United States - led coalition that overthrew the government of
Saddam Hussein. The conflict continued for much of the next decade as an insurgency emerged to oppose the occupying forces and the post-invasion Iraqi
government. An estimated 151,000 to 600,000 or more Iraqis were killed in the first 3 -- 4 years of conflict. The U.S. became re-involved in 2014 at the head of
a new coalition; the insurgency and many dimensions of the civil armed conflict continue. The invasion occurred as part of a declared war against international
terrorism and its sponsors under the administration of U.S. President George W. Bush following the September 11 terrorist attacks.
</item 12>

<item 13>
Declarations of war during World War II
1941 - 06 - 22 Nazi Germany Italy Romania Soviet Union A timed - declaration of war was given by Germany at the time of the attack Invasion
</item 13>

<item 14>
Cabinet of the United States
The heads of the executive departments and all other federal agency heads are nominated by the President and then presented to the Senate for confirmation or
rejection by a simple majority (although before the use of the ``nuclear option ''during the 113th US Congress, they could have been blocked by filibuster,
requiring cloture to be invoked by ​ ⁄ supermajority to further consideration). If approved, they receive their commission scroll, are sworn in and then begin
their duties.
</item 14>

<item 15>
Military history of the United States during World War II
On 11 December 1941, Adolf Hitler and Nazi Germany declared war against the United States, the same day that the United States declared war on Germany and
Italy.
</item 15>

<item 16>
United States declaration of war upon Germany (1941)
December 11, 1941, the United States Congress declared war upon Germany (Pub. L. 77 -- 331, Sess. 1, ch. 564, 55 Stat. 796), hours after Germany declared war on
the United States after the Japanese attack on Pearl Harbor. The vote was 88 -- 0 in the Senate and 393 -- 0 in the House.
</item 16>

<item 17>
Gleiwitz incident
The Gleiwitz incident was a part of a larger operation carried out by Abwehr and SS forces. Other orchestrated incidents were conducted along the Polish-German
border at the same time as the Gleiwitz attack, such as a house burning in the Polish Corridor and spurious propaganda. The project was called Operation Himmler
and comprised incidents giving the appearance of Polish aggression against Germany. German newspapers and politicians, including Adolf Hitler, had made
accusations against Polish authorities for months before the 1939 invasion of organising or tolerating violent ethnic cleansing of ethnic Germans living in
Poland. On 1 September 1939, the day following the Gleiwitz attack, Germany launched Fall Weiss (Case White) the invasion of Poland, which precipitated World
War II in Europe. Hitler cited the border incidents in a speech in the Reichstag on the same day, with three of them called very serious, as justification for
his invasion of Poland. Hitler had told his generals on 22 August, "I will provide a propagandistic casus belli. Its credibility doesn't matter. The victor will
not be asked whether he told the truth".
</item 17>

<item 18>
Daylight saving time
The war's end swung the pendulum back. Farmers continued to dislike DST, and many countries repealed it after the war. Britain was an exception: it retained DST
nationwide but over the years adjusted transition dates for several reasons, including special rules during the 1920s and 1930s to avoid clock shifts on Easter
mornings. The US was more typical: Congress repealed DST after 1919. President Woodrow Wilson, like Willett an avid golfer, vetoed the repeal twice but his
second veto was overridden. Only a few US cities retained DST locally thereafter, including New York so that its financial exchanges could maintain an hour of
arbitrage trading with London, and Chicago and Cleveland to keep pace with New York. Wilson's successor Warren G. Harding opposed DST as a "deception".
Reasoning that people should instead get up and go to work earlier in the summer, he ordered District of Columbia federal employees to start work at 08:00
rather than 09:00 during summer 1922. Some businesses followed suit though many others did not; the experiment was not repeated.
</item 18>

<item 19>
Article One of the United States Constitution
Congress has several powers related to war and the armed forces. Under the War Powers Clause, only Congress may declare war, but in several cases it has,
without declaring war, granted the President the authority to engage in military conflicts. Five wars have been declared in United States' history: the War of
1812, the Mexican -- American War, the Spanish -- American War, World War I and World War II. Some historians argue that the legal doctrines and legislation
passed during the operations against Pancho Villa constitute a sixth declaration of war. Congress may grant letters of marque and reprisal. Congress may
establish and support the armed forces, but no appropriation made for the support of the army may be used for more than two years. This provision was inserted
because the Framers feared the establishment of a standing army, beyond civilian control, during peacetime. Congress may regulate or call forth the state
militias, but the states retain the authority to appoint officers and train personnel. Congress also has exclusive power to make rules and regulations governing
the land and naval forces. Although the executive branch and the Pentagon have asserted an ever - increasing measure of involvement in this process, the U.S.
</item 19>

<item 20>
United States declaration of war on Germany (1917)
On April 2, 1917, President Woodrow Wilson asked a special joint session of the United States Congress for a declaration of war against the German Empire.
Congress responded with the declaration on April 6.
</item 20>

<item 21>
Potsdam Conference
The Potsdam Conference (German: Potsdamer Konferenz) was held at Cecilienhof, the home of Crown Prince Wilhelm, in Potsdam, occupied Germany, from 17 July to 2
August 1945. (In some older documents it is also referred to as the Berlin Conference of the Three Heads of Government of the USSR, USA and UK.) Participants
were the Soviet Union, the United Kingdom, and the United States. The three powers were represented by Communist Party General Secretary Joseph Stalin, Prime
Ministers Winston Churchill and, later, Clement Attlee, and President Harry S. Truman.
</item 21>

<item 22>
Executive Order 12148
Executive Order 12148 was an executive order enacted by President Jimmy Carter on July 20, 1979 to transfer and reassign duties to the newly formed agency,
known as the Federal Emergency Management Agency (FEMA), created by Executive Order 12127. The order combined several federal agencies tasked with emergency
preparedness and civil defense spread across the executive departments into a unified entity that was established as an independent agency, free of Cabinet
interference, with authority as the lead federal agency in a presidentially-declared disaster.
</item 22>

<item 23>
Mr. Smith Goes to Washington
The governor of an unnamed western state, Hubert ``Happy ''Hopper (Guy Kibbee), has to pick a replacement for recently deceased U.S. Senator Sam Foley. His
corrupt political boss, Jim Taylor (Edward Arnold), pressures Hopper to choose his handpicked stooge, while popular committees want a reformer, Henry Hill. The
governor's children want him to select Jefferson Smith (James Stewart), the head of the Boy Rangers. Unable to make up his mind between Taylor's stooge and the
reformer, Hopper decides to flip a coin. When it lands on edge -- and next to a newspaper story on one of Smith's accomplishments -- he chooses Smith,
calculating that his wholesome image will please the people while his naïveté will make him easy to manipulate.
</item 23>

<item 24>
1946 United States House of Representatives elections
Truman was Vice President under President Franklin D. Roosevelt and was thrust into the presidency following Roosevelt's death. Truman did not garner the same
support as the deceased president. Democrats had controlled Congress since 1931, for 16 years, and Roosevelt had been elected to a record four terms in office.
The 1946 election resulted in Republicans picking up 55 seats to win majority control. Joseph William Martin, Jr., Republican of Massachusetts, became Speaker
of the House, exchanging places with Sam Rayburn, Democrat of Texas, who became the new Minority Leader. The Democratic defeat was the largest since they were
trounced in the 1928 pro-Republican wave that brought Herbert Hoover to power.
</item 24>

<item 25>
This Is America, Charlie Brown
This Is America, Charlie Brown is an eight-part animated television miniseries, that depicts a series of events in American history featuring characters from
the Charles M. Schulz comic strip "Peanuts". It aired from 1988 to 1989 on CBS. The first four episodes aired as a weekly series in October and November 1988;
the final four episodes aired monthly from February to May 1989.
</item 25>

<item 26>
Powers of the United States Congress
The Constitution also gives Congress an important role in national defense, including the exclusive power to declare war, to raise and maintain the armed
forces, and to make rules for the military. Some critics charge that the executive branch has usurped Congress's Constitutionally - defined task of declaring
war. While historically presidents initiated the process for going to war, they asked for and received formal war declarations from Congress for the War of
1812, the Mexican -- American War, the Spanish -- American War, World War I, and World War II, although President Theodore Roosevelt's military move into Panama
in 1903 did not get Congressional assent. Presidents have initiated war without Congressional war declarations; Truman called the Korean War a ``police action
''and the Vietnam War lasted over a decade without a declaration of war. In 1970, Time magazine noted:`` All told, it has been calculated, U.S. presidents have
ordered troops into position or action without a formal congressional declaration a total of 149 times'' before 1970.
</item 26>

<item 27>
Chihuahua (state)
The United States Congress declared war on Mexico on May 13, 1846 after only having a few hours to debate. Although President José Mariano Paredes's issuance of
a manifesto on May 23 is sometimes considered the declaration of war, Mexico officially declared war by Congress on July 7. After the American invasion of New
Mexico, Chihuahua sent 12,000 men led by Colonel Vidal to the border to stop the American military advance into the state. The Mexican forces being impatient to
confront the American forces passed beyond El Paso del Norte about 20 miles (32 km) north along the Rio Grande. The first battle that Chihuahua fought was the
battle of El Bracito; the Mexican forces consisting of 500 cavalry and 70 infantry confronted a force of 1,100–1,200 Americans on December 25, 1846. The battle
ended badly by the Mexican forces that were then forced to retreat back into the state of Chihuahua. By December 27, 1846, the American forces occupied El Paso
Del Norte. General Doniphan maintained camp in El Paso Del Norte awaiting supplies and artillery which he received in February 1847.
</item 27>

<item 28>
Pacific War
The official policy of the U.S. Government is that Thailand was not an ally of the Axis, and that the United States was not at war with Thailand. The policy of
the U.S. Government ever since 1945 has been to treat Thailand not as a former enemy, but rather as a country which had been forced into certain actions by
Japanese blackmail, before being occupied by Japanese troops. Thailand has been treated by the United States in the same way as such other Axis-occupied
countries as Belgium, Czechoslovakia, Denmark, Greece, Norway, Poland, and the Netherlands.
</item 28>

<item 29>
United States declaration of war on Japan
On December 8, 1941, the United States Congress declared war (Public Law 77 - 328, 55 STAT 795) on the Empire of Japan in response to that country's surprise
attack on Pearl Harbor the prior day. It was formulated an hour after the Infamy Speech of US President Franklin D. Roosevelt. Japan had sent a message for the
United States to its embassy in Washington earlier, but because of problems at the embassy in decoding the very long message -- the high security level assigned
to the declaration meant that only personnel with very high clearances could decode it, which slowed down the process -- it was not delivered to the U.S.
Secretary of State until after the Pearl Harbor attack. Following the U.S. declaration, Japan's allies, Germany and Italy, declared war on the United States,
bringing the United States fully into World War II.
</item 29>

<item 30>
Gulf War
The Gulf War (2 August 1990 -- 28 February 1991), codenamed Operation Desert Shield (2 August 1990 -- 17 January 1991) for operations leading to the buildup of
troops and defence of Saudi Arabia and Operation Desert Storm (17 January 1991 -- 28 February 1991) in its combat phase, was a war waged by coalition forces
from 35 nations led by the United States against Iraq in response to Iraq's invasion and annexation of Kuwait.
</item 30>

<item 31>
Treaty of Versailles
After the Versailles conference, Democratic President Woodrow Wilson claimed that ``at last the world knows America as the savior of the world! ''However, the
Republican Party, led by Henry Cabot Lodge, controlled the US Senate after the election of 1918, and the senators were divided into multiple positions on the
Versailles question. It proved possible to build a majority coalition, but impossible to build a two - thirds coalition that was needed to pass a treaty.
</item 31>

<item 32>
Patriot Day
A bill to make September 11 a national day of mourning was introduced in the U.S. House on October 25, 2001, by Rep. Vito Fossella (R - NY) with 22 co-sponsors,
among them 11 Democrats and 11 Republicans. The bill requested that the President designate September 11 of each year as Patriot Day. Joint Resolution 71 passed
the House by a vote of 407 -- 0, with 25 members not voting. The bill passed the Senate unanimously on November 30. President Bush signed the resolution into
law on December 18 as Pub. L. 107 -- 89. On September 4, 2002, President Bush used the authority of the resolution to proclaim September 11, 2002, as the first
Patriot Day.
</item 32>

<item 33>
September 11 attacks
At 9:42 am, the Federal Aviation Administration (FAA) grounded all civilian aircraft within the continental U.S., and civilian aircraft already in flight were
told to land immediately. All international civilian aircraft were either turned back or redirected to airports in Canada or Mexico, and were banned from
landing on United States territory for three days. The attacks created widespread confusion among news organizations and air traffic controllers. Among the
unconfirmed and often contradictory news reports aired throughout the day, one of the most prevalent said a car bomb had been detonated at the U.S. State
Department's headquarters in Washington, D.C. Another jet—Delta Air Lines Flight 1989—was suspected of having been hijacked, but the aircraft responded to
controllers and landed safely in Cleveland, Ohio.In an April 2002 interview, Khalid Sheikh Mohammed and Ramzi bin al-Shibh, who are believed to have organized
the attacks, said Flight 93's intended target was the United States Capitol, not the White House.
</item 33>

<item 34>
Powers of the United States Congress
In 1993, one writer noted ``Congress's war power has become the most flagrantly disregarded provision in the Constitution, ''and that the`` real erosion (of
Congressional authority to declare war) began after World War II.'' President George H.W. Bush claimed he could begin Operation Desert Storm and launch a
``deliberate, unhurried, post -- Cold War decision to start a war ''without Congressional approval. Critics charge that President George W. Bush largely
initiated the Iraq War with little debate in Congress or consultation with Congress, despite a Congressional vote on military force authorization. Disagreement
about the extent of congressional versus presidential power regarding war has been present periodically throughout the nation's history.
</item 34>

<item 35>
44th United States Congress
The Forty-fourth United States Congress was a meeting of the legislative branch of the United States federal government, consisting of the United States Senate
and the United States House of Representatives. It met in Washington, D.C. from March 4, 1875, to March 4, 1877, during the seventh and eighth years of Ulysses
S. Grant's presidency. The apportionment of seats in the House of Representatives was based on the Ninth Census of the United States in 1870. For the first time
since the American Civil War, the House had a Democratic majority. The Senate maintained a Republican majority.
</item 35>

<item 36>
Spanish–American War
President McKinley signed a joint Congressional resolution demanding Spanish withdrawal and authorizing the President to use military force to help Cuba gain
independence on April 20, 1898.. In response, Spain severed diplomatic relations with the United States on April 21. On the same day, the U.S. Navy began a
blockade of Cuba. On April 23, Spain stated that it would declare war if the US forces invaded its territory. On April 25, the U.S. Congress declared that a
state of war between the U.S. and Spain had de facto existed since April 21, the day the blockade of Cuba had begun. The United States sent an ultimatum to
Spain demanding that it surrender control of Cuba, but due to Spain not replying soon enough, the United States had assumed Spain had ignored the ultimatum and
continued to occupy Cuba.
</item 36>

<item 37>
William McKinley
William McKinley Jr. (January 29, 1843 – September 14, 1901) was the 25th president of the United States, serving from March 4, 1897, until his assassination
six months into his second term. During his presidency, McKinley led the nation to victory in the Spanish–American War, raised protective tariffs to promote
American industry and kept the nation on the gold standard in a rejection of free silver (effectively, expansionary monetary policy).
</item 37>

<item 38>
Glumpers
Glumpers is a CG animated television series by Motion Pictures, S.A.(Spain) co-produced with Televisió de Catalunya. The series currently consists of one
season, which has 104 episodes of 2 minutes each.
</item 38>

<item 39>
United States declaration of war on Japan
On December 8, 1941, the United States Congress declared war (Public Law 77 - 328, 55 STAT 795) on the Empire of Japan in response to that country's surprise
attack on Pearl Harbor the prior day. It was formulated an hour after the Infamy Speech of US President Franklin D. Roosevelt. Japan had sent a message to the
United States to its embassy in Washington earlier, but because of problems at the embassy in decoding the very long message -- the high - security level
assigned to the declaration meant that only personnel with very high clearances could decode it, which slowed down the process -- it was not delivered to the
U.S. Secretary of State until after the Pearl Harbor attack. Following the U.S. declaration, Japan's allies, Germany and Italy, declared war on the United
States, bringing the United States fully into World War II.
</item 39>

<item 40>
This Divided State
This Divided State is a documentary film by first-time filmmaker Steven Greenstreet that details the conflict that erupted at Utah Valley State College, now
called Utah Valley University, when controversial figure Michael Moore was scheduled to come speak on campus shortly before the 2004 presidential election.
</item 40>

<item 41>
Captain America: The Winter Soldier
Principal photography began on April 1, 2013, at the Raleigh Manhattan Beach Studios in Los Angeles, under the working title Freezer Burn. Scenes taking place
on the Lemurian Star were filmed on the Sea Launch Commander, docked in Long Beach, California. In early May, Dominic Cooper confirmed he would return as Howard
Stark. On May 14, 2013, production moved to Washington, D.C. with filming taking place at the National Mall and the Theodore Roosevelt Bridge. The following
day, Garry Shandling was spotted on set reprising his Iron Man 2 role of Senator Stern. Other filming locations in Washington, D.C. included the Willard Hotel
and Dupont Circle.
</item 41>

<item 42>
Captain Mike Across America
Captain Mike Across America is a film written, directed and narrated by Michael Moore. It was filmed prior to the 2004 election, when the polling margin between
candidates George W. Bush and John Kerry could have tipped either way. It debuted at the Toronto International Film Festival on September 7 and 8, 2007. The
film was re-edited by Moore into "Slacker Uprising", which was released for free on the Internet on September 23, 2008.
</item 42>

<item 43>
American Civil War
Eight remaining slave states continued to reject calls for secession. Outgoing Democratic President James Buchanan and the incoming Republicans rejected
secession as illegal. Lincoln's March 4, 1861, inaugural address declared that his administration would not initiate a civil war. Speaking directly to the
``Southern States '', he attempted to calm their fears of any threats to slavery, reaffirming,`` I have no purpose, directly or indirectly to interfere with the
institution of slavery in the United States where it exists. I believe I have no lawful right to do so, and I have no inclination to do so.'' After Confederate
forces seized numerous federal forts within territory claimed by the Confederacy, efforts at compromise failed and both sides prepared for war. The Confederates
assumed that European countries were so dependent on ``King Cotton ''that they would intervene, but none did, and none recognized the new Confederate States of
America.
</item 43>

<item 44>
Panama Canal Zone
Roosevelt was angered by the Colombians' actions, especially when the Colombian Senate made a counteroffer that was more financially advantageous to Colombia. A
Frenchman who had worked on his nation's canal efforts, Philippe Bunau - Varilla, represented Panamanian insurgents; he met with Roosevelt and with Secretary of
State John Hay, who saw to it that his principals received covert support. When the revolution came in November 1903, the United States intervened to protect
the rebels, who succeeded in taking over the province, declaring it independent as the Republic of Panama. Bunau - Varilla was initially the Panamanian
representative in the United States, though he was about to be displaced by actual Panamanians, and hastily negotiated a treaty, giving the United States a zone
20 miles (32 km) wide and full authority to pass laws to govern that zone. The Panama Canal Zone (Canal Zone, or Zone) excluded Panama City and Colón, but
included four offshore islands, and permitted the United States to add to the zone any additional lands needed to carry on canal operations.
</item 44>

<item 45>
Declaration of war by the United States
The United States has formally declared war against foreign nations five separate times, each upon prior request by the President of the United States. Four of
those five declarations came after hostilities had begun. James Madison reported that in the Federal Convention of 1787, the phrase ``make war ''was changed
to`` declare war'' in order to leave to the Executive the power to repel sudden attacks but not to commence war without the explicit approval of Congress.
Debate continues as to the legal extent of the President's authority in this regard. Public opposition to American involvement in foreign wars, particularly
during the 1930s, was expressed as support for a Constitutional Amendment that would require a national referendum on a declaration of war. Several
Constitutional Amendments, such as the Ludlow Amendment, have been proposed that would require a national referendum on a declaration of war.
</item 45>

<item 46>
Aaron Friedberg
Aaron Louis Friedberg (born April 16, 1956) served from 2003 to 2005 in the office of the Vice President of the United States as deputy assistant for
national-security affairs and director of policy planning.
</item 46>

<item 47>
Lewis A. Grant
Lewis Addison Grant (January 17, 1828 – March 20, 1918) was a teacher, lawyer, soldier in the Union Army during the American Civil War, and later United States
Assistant Secretary of War. He was among the leading officers from the state of Vermont, and received the Medal of Honor for "personal gallantry and
intrepidity."
</item 47>

<item 48>
Separation of powers under the United States Constitution
Executive power is vested, with exceptions and qualifications, in the President. By law (Section 2.) the president becomes the Commander in Chief of the Army
and Navy, Militia of several states when called into service, has power to make treaties and appointments to office "with the Advice and Consent of the Senate,"
receive Ambassadors and Public Ministers, and "take care that the laws be faithfully executed" (Section 3.) By using these words, the Constitution does not
require the president to personally enforce the law; rather, officers subordinate to the president may perform such duties. The Constitution empowers the
president to ensure the faithful execution of the laws made by Congress and approved by the President. Congress may itself terminate such appointments, by
impeachment, and restrict the president. Bodies such as the War Claims Commission, the Interstate Commerce Commission and the Federal Trade Commission—all
quasi-judicial—often have direct Congressional oversight.
</item 48>

<item 49>
President of the Continental Congress
Fourteen men served as president of Congress. The first was Peyton Randolph, who was elected on September 5, 1774. The last president, Cyrus Griffin, resigned
in November 1788. President John Hancock is remembered for his large, bold signature on the Declaration of Independence, which was adopted and signed during his
presidency.
</item 49>

<item 50>
Declaration of war by the United States
For the United States, Article One, Section Eight of the Constitution says ``Congress shall have power to... declare War. ''However, that passage provides no
specific format for what form legislation must have in order to be considered a`` declaration of war'' nor does the Constitution itself use this term. In the
courts, the United States Court of Appeals for the First Circuit, in Doe v. Bush, said: ``(T) he text of the October Resolution itself spells out justifications
for a war and frames itself as an 'authorization' of such a war. ''in effect saying an authorization suffices for declaration and what some may view as a formal
Congressional`` Declaration of War'' was not required by the Constitution.
</item 50>
=== END ITEM id=d8d23f6e78af1d5f ===
