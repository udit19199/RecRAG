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

=== ITEM id=9f9a8c0568749244 ===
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
European Union law
The European Commission is the main executive body of the European Union. Article 17(1) of the Treaty on European Union states the Commission should "promote
the general interest of the Union" while Article 17(3) adds that Commissioners should be "completely independent" and not "take instructions from any
Government". Under article 17(2), "Union legislative acts may only be adopted on the basis of a Commission proposal, except where the Treaties provide
otherwise." This means that the Commission has a monopoly on initiating the legislative procedure, although the Council is the "de facto catalyst of many
legislative initiatives". The Parliament can also formally request the Commission to submit a legislative proposal but the Commission can reject such a
suggestion, giving reasons. The Commission's President (currently an ex-Luxembourg Prime Minister, Jean-Claude Juncker) sets the agenda for the EU's work.
Decisions are taken by a simple majority vote, usually through a "written procedure" of circulating the proposals and adopting if there are no objections.
</item 1>

<item 2>
European Rapid Operational Force
The European Rapid Operational Force (EUROFOR) was a multinational rapid reaction force composed of forces from four states of the European Union: Italy,
France, Portugal and Spain. It had a permanent staff capable of commanding operations, involving commitments of up to a Light Division in size. Eurofor was
formed in May 1995 in Lisbon, and was answerable to the Western European Union (WEU) directly. It was tasked with performing Petersberg tasks, including
humanitarian, peacekeeping and peace enforcement missions. With the merger of several WEU elements into the European Union, Eurofor had by and large become part
of the Common Security and Defence Policy. It was eventually transformed into an EU Battlegroup and was on standby from 1 July until 31 December 2011. On 2 July
2012, Eurofor was dissolved.
</item 2>

<item 3>
European Central Bank
The Executive Board is responsible for the implementation of monetary policy (defined by the Governing Council) and the day-to-day running of the bank. It can
issue decisions to national central banks and may also exercise powers delegated to it by the Governing Council. It is composed of the President of the Bank
(currently Mario Draghi), the Vice-President (currently Vitor Constâncio) and four other members. They are all appointed for non-renewable terms of eight years.
They are appointed "from among persons of recognised standing and professional experience in monetary or banking matters by common accord of the governments of
the Member States at the level of Heads of State or Government, on a recommendation from the Council, after it has consulted the European Parliament and the
Governing Council of the ECB". The Executive Board normally meets every Tuesday.
</item 3>

<item 4>
Germany
The German government sees development policy as a joint responsibility of the international community. It was the world's third biggest aid donor in 2009 after
the United States and France.In 1999, Chancellor Gerhard Schröder's government defined a new basis for German foreign policy by taking part in the NATO
decisions surrounding the Kosovo War and by sending German troops into combat for the first time since 1945. The governments of Germany and the United States
are close political allies. Cultural ties and economic interests have crafted a bond between the two countries resulting in Atlanticism.
</item 4>

<item 5>
Germany
In 2011, 33% of Germans were not members of officially recognised religious associations with special status. Irreligion in Germany is strongest in the former
East Germany, which used to be predominantly Protestant before state atheism, and major metropolitan areas.A 2017 estimate even shows that 37.0% of the German
population were nonconfessional.Islam is the second largest religion in the country. In the 2011 census, 1.9% of the census population (1.52 million people)
gave their religion as Islam, but this figure is deemed unreliable because a disproportionate number of adherents of this religion (and other religions, such as
Judaism) are likely to have made use of their right not to answer the question. Figures from Religionswissenschaftlicher Medien- und Informationsdienst suggest
a figure of 4.4 to 4.7 million (around 5.5% of the population) in 2015. A study conducted by the Federal Office for Migration and Refugees found that between
2011 and 2015 the Muslim population rose by 1.2 million people, mostly due to immigration.
</item 5>

<item 6>
Angela Merkel
Merkel was born in Hamburg in then-West Germany and moved to East Germany as an infant when her father, a Lutheran clergyman, received a pastorate in Perleberg.
She obtained a doctorate in quantum chemistry in 1986 and worked as a research scientist until 1989. Merkel entered politics in the wake of the Revolutions of
1989, and briefly served as a deputy spokesperson for the first democratically elected East German Government headed by Lothar de Maizière in 1990. Following
German reunification in 1990, Merkel was elected to the Bundestag for the state of Mecklenburg-Vorpommern, and has been reelected ever since. As the protégée of
Chancellor Helmut Kohl, Merkel was appointed as the Federal Minister for Women and Youth in Kohl's government in 1991, and became the Federal Minister for the
Environment, Nature Conservation and Nuclear Safety in 1994. After her party lost the federal election in 1998, Merkel was elected Secretary-General of the CDU
before becoming the party's first female leader two years later in the aftermath of a donations scandal that toppled Wolfgang Schäuble.
</item 6>

<item 7>
Germans
Since the 2006 FIFA World Cup, the internal and external evaluation of Germany's national image has changed. In the annual Nation Brands Index global survey,
Germany became significantly and repeatedly more highly ranked after the tournament. People in 20 different states assessed the country's reputation in terms of
culture, politics, exports, its people and its attractiveness to tourists, immigrants and investments. Germany has been named the world's second most valued
nation among 50 countries in 2010. Another global opinion poll, for the BBC, revealed that Germany is recognised for the most positive influence in the world in
2010. A majority of 59% have a positive view of the country, while 14% have a negative view.
</item 7>

<item 8>
Germany and the United Nations
Both Germanys were admitted as full members of the United Nations (UN) on 18 September 1973. The two countries eventually merged on 3 October 1990, signifying
an end of the Cold war era. Today, Germany is the third largest contributor to the UN budget, after the United States and Japan, with 190 million US dollars, or
roughly 8% of the UN budget for the 2010 - 11 biennial budget.
</item 8>

<item 9>
European Movement International
The European Movement International is a lobbying association that coordinates the efforts of associations and national councils with the goal of promoting
European integration, and disseminating information about it.
</item 9>

<item 10>
European Central Bank
The primary objective of the European Central Bank, as mandated in Article 2 of the Statute of the ECB, is to maintain price stability within the Eurozone. The
basic tasks, as defined in Article 3 of the Statute, are to define and implement the monetary policy for the Eurozone, to conduct foreign exchange operations,
to take care of the foreign reserves of the European System of Central Banks and operation of the financial market infrastructure under the TARGET2 payments
system and the technical platform (currently being developed) for settlement of securities in Europe (TARGET2 Securities). The ECB has, under Article 16 of its
Statute, the exclusive right to authorise the issuance of euro banknotes. Member states can issue euro coins, but the amount must be authorised by the ECB
beforehand.
</item 10>

<item 11>
Enlargement of the European Union
The EU's predecessor, the European Economic Community, was founded with the Inner Six member states in 1958, when the Treaty of Rome came into force. Since
then, the EU's membership has grown to twenty - eight, with the latest member state being Croatia, which joined in July 2013. The most recent territorial
enlargement of the EU was the incorporation of Mayotte in 2014. The most notable territorial reductions of the EU, and its predecessors, were the exit of
Algeria upon independence in 1962 and the exit of Greenland in 1985.
</item 11>

<item 12>
European Central Bank
The European Central Bank (ECB; German: Europäische Zentralbank (EZB), French: Banque centrale européenne (BCE)) is the central bank for the euro and
administers monetary policy of the eurozone, which consists of 19 EU member states and is one of the largest currency areas in the world. It is one of the
world's most important central banks and is one of the seven institutions of the European Union (EU) listed in the Treaty on European Union (TEU). The capital
stock of the bank is owned by the central banks of all 28 EU member states. The Treaty of Amsterdam established the bank in 1998, and it is headquartered in
Frankfurt, Germany. As of 2015 the President of the ECB is Mario Draghi, former governor of the Bank of Italy, former member of the World Bank, and former
managing director of the Goldman Sachs international division (2002 -- 2005). The bank primarily occupied the Eurotower prior to, and during, the construction
of the new headquarters.
</item 12>

<item 13>
German reunification
The German reunification (German: Deutsche Wiedervereinigung) was the process in 1990 in which the German Democratic Republic (GDR (German: DDR) / East Germany)
became part of the Federal Republic of Germany (FRG (German: BRD) / West Germany) to form the reunited nation of Germany, and when Berlin reunited into a single
city, as provided by its then Grundgesetz constitution Article 23. The end of the unification process is officially referred to as German unity (German:
Deutsche Einheit), celebrated on 3 October (German Unity Day) (German: Tag der deutschen Einheit). Following German reunification, Berlin was once again
designated as the capital of united Germany.
</item 13>

<item 14>
European Central Bank
The European Central Bank had stepped up the buying of member nations debt. In response to the crisis of 2010, some proposals have surfaced for a collective
European bond issue that would allow the central bank to purchase a European version of US Treasury bills. To make European sovereign debt assets more similar
to a US Treasury, a collective guarantee of the member states' solvency would be necessary.[b] But the German government has resisted this proposal, and other
analyses indicate that "the sickness of the euro" is due to the linkage between sovereign debt and failing national banking systems. If the European central
bank were to deal directly with failing banking systems sovereign debt would not look as leveraged relative to national income in the financially weaker member
states.
</item 14>

<item 15>
European Space Operations Centre
The European Space Operations Centre (ESOC) serves as the main mission control centre for the European Space Agency (ESA) and is located in Darmstadt, Germany.
ESOC's primary function is the operation of unmanned spacecraft on behalf of ESA and the launch and early orbit phases (LEOP) of ESA and third-party missions.
The Centre is also responsible for a range of operations-related activities within ESA and in cooperation with ESA's industry and international partners,
including ground systems engineering, software development, flight dynamics and navigation, development of mission control tools and techniques and space debris
studies.
</item 15>

<item 16>
Germany
Germany has a network of 227 diplomatic missions abroad and maintains relations with more than 190 countries. As of 2011, Germany is the largest contributor to
the budget of the European Union (providing 20%) and the third largest contributor to the UN (providing 8%). Germany is a member of NATO, the OECD, the G8, the
G20, the World Bank and the IMF. It has played an influential role in the European Union since its inception and has maintained a strong alliance with France
and all neighbouring countries since 1990. Germany promotes the creation of a more unified European political, economic and security apparatus.The development
policy of Germany is an independent area of foreign policy. It is formulated by the Federal Ministry for Economic Cooperation and Development and carried out by
the implementing organisations. The German government sees development policy as a joint responsibility of the international community.
</item 16>

<item 17>
Friedrich Ebert Foundation
The Friedrich Ebert Foundation ("German: Friedrich-Ebert-Stiftung; Abbreviation: FES") is a German political foundation associated with the Social Democratic
Party of Germany (SPD), yet independent of it. Established in 1925 as the political legacy of Friedrich Ebert, Germany's first democratically elected President,
it is the largest and oldest of the German party-associated foundations. It is headquartered in Bonn and Berlin, and has offices and projects in over 100
countries. It is Germany's oldest organisation to promote democracy, political education, and promote students of outstanding intellectual abilities and
personality.
</item 17>

<item 18>
Germans
Pan-Germanism's origins began in the early 19th century following the Napoleonic Wars. The wars launched a new movement that was born in France itself during
the French Revolution. Nationalism during the 19th century threatened the old aristocratic regimes. Many ethnic groups of Central and Eastern Europe had been
divided for centuries, ruled over by the old Monarchies of the Romanovs and the Habsburgs. Germans, for the most part, had been a loose and disunited people
since the Reformation when the Holy Roman Empire was shattered into a patchwork of states. The new German nationalists, mostly young reformers such as Johann
Tillmann of East Prussia, sought to unite all the German-speaking and ethnic-German (Volksdeutsche) people.
</item 18>

<item 19>
Bernd Hüttemann
Bernd Hüttemann (born December 8, 1970 in Paderborn) is Vice President of the European Movement International and Secretary General of the European Movement
Germany.
</item 19>

<item 20>
Green
In the 1980s green became the color of a number of new European political parties organized around an agenda of environmentalism. Green was chosen for its
association with nature, health, and growth. The largest green party in Europe is Alliance '90/The Greens (German: Bündnis 90/Die Grünen) in Germany, which was
formed in 1993 from the merger of the German Green Party, founded in West Germany in 1980, and Alliance 90, founded during the Revolution of 1989–1990 in East
Germany. In the 2009 federal elections, the party won 10.7% of the votes and 68 out of 622 seats in the Bundestag.
</item 20>
=== END ITEM id=9f9a8c0568749244 ===
