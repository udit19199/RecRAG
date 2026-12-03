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

This file has 3 items.

=== ITEM id=2b424ac5fa9212de ===
Gold sentences and facts:
Sentence 0: The European Central Bank (ECB; German: Europäische Zentralbank (EZB), French: Banque centrale européenne (BCE)) is the central bank for the euro and administers monetary policy of the eurozone, which consists of 19 EU member states and is one of the largest currency areas in the world. It is one of the world's most important central banks and is one of the seven institutions of the European Union (EU) listed in the Treaty on European Union (TEU). The capital stock of the bank is owned by the central banks of all 28 EU member states. The Treaty of Amsterdam established the bank in 1998, and it is headquartered in Frankfurt, Germany. As of 2015 the President of the ECB is Mario Draghi, former governor of the Bank of Italy, former member of the World Bank, and former managing director of the Goldman Sachs international division (2002 -- 2005). The bank primarily occupied the Eurotower prior to, and during, the construction of the new headquarters.
  Fact 0.0: The European Central Bank (ECB) is the central bank for the euro.
  Fact 0.1: The ECB administers monetary policy of the eurozone.
  Fact 0.2: The eurozone consists of 19 EU member states.
  Fact 0.3: The eurozone is one of the largest currency areas in the world.
  Fact 0.4: The ECB is one of the world's most important central banks.
  Fact 0.5: The ECB is one of the seven institutions of the European Union listed in the Treaty on European Union (TEU).
  Fact 0.6: The capital stock of the ECB is owned by the central banks of all 28 EU member states.
  Fact 0.7: The Treaty of Amsterdam established the ECB in 1998.
  Fact 0.8: The ECB is headquartered in Frankfurt, Germany.
  Fact 0.9: As of 2015, the President of the ECB is Mario Draghi.
  Fact 0.10: Mario Draghi is a former governor of the Bank of Italy.
  Fact 0.11: Mario Draghi is a former member of the World Bank.
  Fact 0.12: Mario Draghi is a former managing director of the Goldman Sachs international division (2002–2005).
  Fact 0.13: The ECB primarily occupied the Eurotower prior to and during the construction of its new headquarters.
Sentence 1: The primary objective of the European Central Bank, as mandated in Article 2 of the Statute of the ECB, is to maintain price stability within the Eurozone. The basic tasks, as defined in Article 3 of the Statute, are to define and implement the monetary policy for the Eurozone, to conduct foreign exchange operations, to take care of the foreign reserves of the European System of Central Banks and operation of the financial market infrastructure under the TARGET2 payments system and the technical platform (currently being developed) for settlement of securities in Europe (TARGET2 Securities). The ECB has, under Article 16 of its Statute, the exclusive right to authorise the issuance of euro banknotes. Member states can issue euro coins, but the amount must be authorised by the ECB beforehand.
  Fact 1.0: The primary objective of the ECB, as mandated in Article 2 of the Statute of the ECB, is to maintain price stability within the Eurozone.
  Fact 1.1: The basic tasks of the ECB, as defined in Article 3 of the Statute, are to define and implement the monetary policy for the Eurozone.
  Fact 1.2: The basic tasks of the ECB include conducting foreign exchange operations.
  Fact 1.3: The basic tasks of the ECB include taking care of the foreign reserves of the European System of Central Banks.
  Fact 1.4: The basic tasks of the ECB include operating the financial market infrastructure under the TARGET2 payments system.
  Fact 1.5: The basic tasks of the ECB include operating the technical platform (currently being developed) for settlement of securities in Europe (TARGET2 Securities).
  Fact 1.6: Under Article 16 of its Statute, the ECB has the exclusive right to authorise the issuance of euro banknotes.
  Fact 1.7: Member states can issue euro coins.
  Fact 1.8: The amount of euro coins that member states issue must be authorised by the ECB beforehand.

Retrieved items:
<item 1>
European Union law
[citation needed] Since Ireland refused to consent to changes in the Treaty of Lisbon 2007, there remains one Commissioner for each of the 28 member states,
including the President and the High Representative for Foreign and Security Policy (currently Federica Mogherini). The Commissioners (and most importantly, the
portfolios they will hold) are bargained over intensively by the member states. The Commissioners, as a block, are then subject to a qualified majority vote of
the Council to approve, and majority approval of the Parliament. The proposal to make the Commissioners be drawn from the elected Parliament, was not adopted in
the Treaty of Lisbon. This means Commissioners are, through the appointment process, the unelected subordinates of member state governments.
</item 1>

<item 2>
Gold reserve
Top 20 according to World Gold Council's latest rankings (as at September 2017) Rank Country / Organization Gold holdings (in tonnes) Gold's share of forex
reserves United States 8,133.5 74.6% Germany 3,374.1 69.1% International Monetary Fund 2,814.0 N / A Italy 2,451.8 67.2% 5 France 2,435.9 65.0% 6 China 1,842.6
2.4% 7 Russia 1,729.4 16.8% 8 Switzerland 1,040.0 5.5% 9 Japan 765.2 2.5% 10 Netherlands 612.5 66.0% 11 India 557.8 5.8% 12 European Central Bank 504.8 24.0% 13
Turkey 482.9 18.3% 14 Taiwan 423.6 3.7% 15 Portugal 382.5 58.6% 16 Saudi Arabia 322.9 2.6% 17 United Kingdom 310.3 7.
</item 2>

<item 3>
European Space Operations Centre
The European Space Operations Centre (ESOC) serves as the main mission control centre for the European Space Agency (ESA) and is located in Darmstadt, Germany.
ESOC's primary function is the operation of unmanned spacecraft on behalf of ESA and the launch and early orbit phases (LEOP) of ESA and third-party missions.
The Centre is also responsible for a range of operations-related activities within ESA and in cooperation with ESA's industry and international partners,
including ground systems engineering, software development, flight dynamics and navigation, development of mission control tools and techniques and space debris
studies.
</item 3>

<item 4>
European Central Bank
From late 2009 a handful of mainly southern eurozone member states started being unable to repay their national Euro-denominated government debt or to finance
the bail-out of troubled financial sectors under their national supervision without the assistance of third parties. This so-called European debt crisis began
after Greece's new elected government stopped masking its true indebtedness and budget deficit and openly communicated the imminent danger of a Greek sovereign
default. Seeing a sovereign default in the eurozone as a shock, the general public, international and European institutions, and the financial community started
to intensively reassess the economic situation and creditworthiness of eurozone states. Those eurozone states being assessed as not financially sustainable
enough on their current path, faced waves of credit rating downgrades and rising borrowing costs including increasing interest rate spreads. As a consequence,
the ability of these states to borrow new money to further finance their budget deficits or to refinance existing unsustainable debt levels was strongly
reduced.
</item 4>

<item 5>
Marshall Plan
The Marshall Plan (officially the European Recovery Program, ERP) was an American initiative to aid Western Europe, in which the United States gave over $12
billion (nearly $100 billion in 2016 US dollars) in economic assistance to help rebuild Western European economies after the end of World War II. The plan was
in operation for four years beginning on April 3, 1948. The goals of the United States were to rebuild war - torn regions, remove trade barriers, modernize
industry, improve European prosperity, and prevent the spread of Communism. The Marshall Plan required a lessening of interstate barriers, a dropping of many
regulations, and encouraged an increase in productivity, trade union membership, as well as the adoption of modern business procedures.
</item 5>

<item 6>
Callisto (moon)
Formerly proposed for a launch in 2020, the Europa Jupiter System Mission (EJSM) was a joint NASA/ESA proposal for exploration of Jupiter's moons. In February
2009 it was announced that ESA/NASA had given this mission priority ahead of the Titan Saturn System Mission. ESA's contribution still faced funding competition
from other ESA projects. EJSM consisted of the NASA-led Jupiter Europa Orbiter, the ESA-led Jupiter Ganymede Orbiter, and possibly a JAXA-led Jupiter
Magnetospheric Orbiter.
</item 6>

<item 7>
European Central Bank
The Executive Board is responsible for the implementation of monetary policy (defined by the Governing Council) and the day-to-day running of the bank. It can
issue decisions to national central banks and may also exercise powers delegated to it by the Governing Council. It is composed of the President of the Bank
(currently Mario Draghi), the Vice-President (currently Vitor Constâncio) and four other members. They are all appointed for non-renewable terms of eight years.
They are appointed "from among persons of recognised standing and professional experience in monetary or banking matters by common accord of the governments of
the Member States at the level of Heads of State or Government, on a recommendation from the Council, after it has consulted the European Parliament and the
Governing Council of the ECB". The Executive Board normally meets every Tuesday.
</item 7>

<item 8>
Estonia
As a member of the European Union, Estonia is considered a high-income economy by the World Bank. The GDP (PPP) per capita of the country, a good indicator of
wealth, was in 2015 $28,781 according to the IMF, between that of Slovak Republic and Lithuania, but below that of other long-time EU members such as Italy or
Spain. The country is ranked 8th in the 2015 Index of Economic Freedom, and the 4th freest economy in Europe. Because of its rapid growth, Estonia has often
been described as a Baltic Tiger beside Lithuania and Latvia. Beginning 1 January 2011, Estonia adopted the euro and became the 17th eurozone member state.
</item 8>

<item 9>
Tanzania
United States President Barack Obama and key advisers introduced a series of regulatory proposals in June 2009. The proposals address consumer protection,
executive pay, bank financial cushions or capital requirements, expanded regulation of the shadow banking system and derivatives, and enhanced authority for the
Federal Reserve to safely wind-down systemically important institutions, among others. In January 2010, Obama proposed additional regulations limiting the
ability of banks to engage in proprietary trading. The proposals were dubbed "The Volcker Rule", in recognition of Paul Volcker, who has publicly argued for the
proposed changes.
</item 9>

<item 10>
History of the euro
The euro came into existence on 1 January 1999, although it had been a goal of the European Union (EU) and its predecessors since the 1960s. After tough
negotiations, particularly due to opposition from the United Kingdom, the Maastricht Treaty entered into force in 1993 with the goal of creating an economic and
monetary union by 1999 for all EU states except the UK and Denmark (even though Denmark has a fixed exchange rate policy with the euro).
</item 10>

<item 11>
History of economic thought
Milton Friedman (1912 -- 2006) of the Chicago School of Economics is one of the most influential economists of the late 20th, century, receiving the Nobel Prize
in Economics in 1976. He is known for A Monetary History of the United States (1963), in which he argued that the Great Depression was caused by the policies of
the Federal Reserve. Friedman argues that laissez - faire government policy is more desirable than government intervention in the economy. Governments should
aim for a neutral monetary policy oriented toward long - run economic growth, by gradual expansion of the money supply. He advocates the quantity theory of
money, that general prices are determined by money. Therefore, active monetary (e.g. easy credit) or fiscal (e.g. tax and spend) policy can have unintended
negative effects. In Capitalism and Freedom (1962), Friedman wrote:
</item 11>

<item 12>
European Union law
Although the European Union does not have a codified constitution, like every political body it has laws which "constitute" its basic governance structure. The
EU's primary constitutional sources are the Treaty on European Union (TEU) and the Treaty on the Functioning of the European Union (TFEU), which have been
agreed or adhered to among the governments of all 28 member states. The Treaties establish the EU's institutions, list their powers and responsibilities, and
explain the areas in which the EU can legislate with Directives or Regulations. The European Commission has the initiative to propose legislation. During the
ordinary legislative procedure, the Council (which are ministers from member state governments) and the European Parliament (elected by citizens) can make
amendments and must give their consent for laws to pass. The Commission oversees departments and various agencies that execute or enforce EU law. The "European
Council" (rather than the Council, made up of different government Ministers) is composed of the Prime Ministers or executive Presidents of the member states.
It appoints the Commissioners and the board of the European Central Bank.
</item 12>

<item 13>
Chile
The Central Bank of Chile in Santiago serves as the central bank for the country. The Chilean currency is the Chilean peso (CLP). Chile is one of South
America's most stable and prosperous nations, leading Latin American nations in human development, competitiveness, income per capita, globalization, economic
freedom, and low perception of corruption. Since July 2013, Chile is considered by the World Bank as a ``high - income economy ''.
</item 13>

<item 14>
Cyprus Popular Bank
She tendered her resignation due to disagreements, with the Governor of the Central Bank of Cyprus and the Central Bank Board members, who amended the lawyers
of the legacy entity, without consulting her. Veteran banker Chris Pavlou who is an expert in Treasury and risk management took over as Special Administrator of
the legacy entity in April 2015 until December 2016. The legacy entity is pursuing legal action against former major shareholder Marfin Investment Group.
</item 14>

<item 15>
Strasbourg
Strasbourg (/ˈstræzbɜːrɡ/, French pronunciation: ​[stʁaz.buʁ, stʁas.buʁ]; Alsatian: Strossburi; German: Straßburg, [ˈʃtʁaːsbʊɐ̯k]) is the capital and largest
city of the Alsace-Champagne-Ardenne-Lorraine (ACAL) region in eastern France and is the official seat of the European Parliament. Located close to the border
with Germany, it is the capital of the Bas-Rhin département. The city and the region of Alsace were historically predominantly Alemannic-speaking, hence the
city's Germanic name. In 2013, the city proper had 275,718 inhabitants, Eurométropole de Strasbourg (Greater Strasbourg) had 475,934 inhabitants and the
Arrondissement of Strasbourg had 482,384 inhabitants.
</item 15>

<item 16>
European Central Bank
The primary objective of the European Central Bank, as mandated in Article 2 of the Statute of the ECB, is to maintain price stability within the Eurozone. The
basic tasks, as defined in Article 3 of the Statute, are to define and implement the monetary policy for the Eurozone, to conduct foreign exchange operations,
to take care of the foreign reserves of the European System of Central Banks and operation of the financial market infrastructure under the TARGET2 payments
system and the technical platform (currently being developed) for settlement of securities in Europe (TARGET2 Securities). The ECB has, under Article 16 of its
Statute, the exclusive right to authorise the issuance of euro banknotes. Member states can issue euro coins, but the amount must be authorised by the ECB
beforehand.
</item 16>

<item 17>
Governor of the Bank of England
The 120th and current Governor is the Canadian Mark Carney, appointed in 2013. He is the first non-Briton to be appointed to the post, but made a commitment to
the Prime Minister to take up British citizenship.
</item 17>

<item 18>
Scottish Parliament
Reserved matters are subjects that are outside the legislative competence of the Scotland Parliament. The Scottish Parliament is unable to legislate on such
issues that are reserved to, and dealt with at, Westminster (and where Ministerial functions usually lie with UK Government ministers). These include abortion,
broadcasting policy, civil service, common markets for UK goods and services, constitution, electricity, coal, oil, gas, nuclear energy, defence and national
security, drug policy, employment, foreign policy and relations with Europe, most aspects of transport safety and regulation, National Lottery, protection of
borders, social security and stability of UK's fiscal, economic and monetary system.
</item 18>

<item 19>
European Union law
The European Commission is the main executive body of the European Union. Article 17(1) of the Treaty on European Union states the Commission should "promote
the general interest of the Union" while Article 17(3) adds that Commissioners should be "completely independent" and not "take instructions from any
Government". Under article 17(2), "Union legislative acts may only be adopted on the basis of a Commission proposal, except where the Treaties provide
otherwise." This means that the Commission has a monopoly on initiating the legislative procedure, although the Council is the "de facto catalyst of many
legislative initiatives". The Parliament can also formally request the Commission to submit a legislative proposal but the Commission can reject such a
suggestion, giving reasons. The Commission's President (currently an ex-Luxembourg Prime Minister, Jean-Claude Juncker) sets the agenda for the EU's work.
Decisions are taken by a simple majority vote, usually through a "written procedure" of circulating the proposals and adopting if there are no objections.
</item 19>

<item 20>
European Movement International
The European Movement International is a lobbying association that coordinates the efforts of associations and national councils with the goal of promoting
European integration, and disseminating information about it.
</item 20>

<item 21>
Reserve Bank of India
The Reserve Bank of India (RBI) is India's central banking institution, which controls the monetary policy of the Indian rupee. It commenced its operations on 1
April 1935 during the British Rule in accordance with the provisions of the Reserve Bank of India Act, 1934. The original share capital was divided into shares
of 100 each fully paid, which were initially owned entirely by private shareholders. Following India's independence on 15 August 1947, the RBI was nationalised
on 1 January 1949.
</item 21>

<item 22>
Statutory liquidity ratio
The SLR is commonly used to control inflation and fuel growth, by increasing or decreasing it respectively. This counter acts by decreasing or increasing the
money supply in the system respectively. Indian banks' holdings of government securities are now close to the statutory minimum that banks are required to hold
to comply with existing regulation. When measured in rupees, such holdings decreased for the first time in a little less than 40 years (since the
nationalisation of banks in 1969) in 2005 -- 06. currently it is 20 percent.
</item 22>

<item 23>
European Central Bank
Although the ECB is governed by European law directly and thus not by corporate law applying to private law companies, its set-up resembles that of a
corporation in the sense that the ECB has shareholders and stock capital. Its capital is five billion euros which is held by the national central banks of the
member states as shareholders. The initial capital allocation key was determined in 1998 on the basis of the states' population and GDP, but the key is
adjustable. Shares in the ECB are not transferable and cannot be used as collateral.
</item 23>

<item 24>
European Court of Auditors
It is frequently claimed that annual accounts have not been certified by the external auditor since 1994. In its annual report on the implementation of the 2009
EU Budget, the Court of Auditors found that the two biggest areas of the EU budget, agriculture and regional spending, have not been signed off on and remain
``materially affected by error ''.
</item 24>

<item 25>
Bank of England
In 1998, it became an independent public organisation, wholly owned by the Treasury Solicitor on behalf of the government, with independence in setting monetary
policy.
</item 25>

<item 26>
European Rapid Operational Force
The European Rapid Operational Force (EUROFOR) was a multinational rapid reaction force composed of forces from four states of the European Union: Italy,
France, Portugal and Spain. It had a permanent staff capable of commanding operations, involving commitments of up to a Light Division in size. Eurofor was
formed in May 1995 in Lisbon, and was answerable to the Western European Union (WEU) directly. It was tasked with performing Petersberg tasks, including
humanitarian, peacekeeping and peace enforcement missions. With the merger of several WEU elements into the European Union, Eurofor had by and large become part
of the Common Security and Defence Policy. It was eventually transformed into an EU Battlegroup and was on standby from 1 July until 31 December 2011. On 2 July
2012, Eurofor was dissolved.
</item 26>

<item 27>
Bernd Hüttemann
Bernd Hüttemann (born December 8, 1970 in Paderborn) is Vice President of the European Movement International and Secretary General of the European Movement
Germany.
</item 27>

<item 28>
Save Italy
Save Italy is the name of the economic recovery plan Italian Prime Minister Mario Monti. The package of fiscal adjustments is worth €30 billion ($40 billion)
over three years, and includes tax increases, pension cuts, stronger protection against tax evasion, and an increase in the retirement age. The reform package
is meant to reduce debt, balance the budget and increase investor confidence.
</item 28>

<item 29>
Estonia
The Prime Minister has the right to appoint a maximum of three such ministers, as the limit of ministers in one government is fifteen. It is also known as the
cabinet. The cabinet carries out the country's domestic and foreign policy, shaped by parliament; it directs and co-ordinates the work of government
institutions and bears full responsibility for everything occurring within the authority of executive power. The government, headed by the Prime Minister, thus
represents the political leadership of the country and makes decisions in the name of the whole executive power.
</item 29>

<item 30>
European Central Bank
The European Central Bank (ECB; German: Europäische Zentralbank (EZB), French: Banque centrale européenne (BCE)) is the central bank for the euro and
administers monetary policy of the eurozone, which consists of 19 EU member states and is one of the largest currency areas in the world. It is one of the
world's most important central banks and is one of the seven institutions of the European Union (EU) listed in the Treaty on European Union (TEU). The capital
stock of the bank is owned by the central banks of all 28 EU member states. The Treaty of Amsterdam established the bank in 1998, and it is headquartered in
Frankfurt, Germany. As of 2015 the President of the ECB is Mario Draghi, former governor of the Bank of Italy, former member of the World Bank, and former
managing director of the Goldman Sachs international division (2002 -- 2005). The bank primarily occupied the Eurotower prior to, and during, the construction
of the new headquarters.
</item 30>

<item 31>
Tanzania
In a June 2008 speech, President and CEO of the New York Federal Reserve Bank Timothy Geithner—who in 2009 became Secretary of the United States Treasury—placed
significant blame for the freezing of credit markets on a "run" on the entities in the "parallel" banking system, also called the shadow banking system. These
entities became critical to the credit markets underpinning the financial system, but were not subject to the same regulatory controls. Further, these entities
were vulnerable because of maturity mismatch, meaning that they borrowed short-term in liquid markets to purchase long-term, illiquid and risky assets. This
meant that disruptions in credit markets would make them subject to rapid deleveraging, selling their long-term assets at depressed prices. He described the
significance of these entities:
</item 31>

<item 32>
Enlargement of the European Union
The EU's predecessor, the European Economic Community, was founded with the Inner Six member states in 1958, when the Treaty of Rome came into force. Since
then, the EU's membership has grown to twenty - eight, with the latest member state being Croatia, which joined in July 2013. The most recent territorial
enlargement of the EU was the incorporation of Mayotte in 2014. The most notable territorial reductions of the EU, and its predecessors, were the exit of
Algeria upon independence in 1962 and the exit of Greenland in 1985.
</item 32>

<item 33>
Greece
According to the Constitution, executive power is exercised by the President of the Republic and the Government. From the Constitutional amendment of 1986 the
President's duties were curtailed to a significant extent, and they are now largely ceremonial; most political power thus lies in the hands of the Prime
Minister. The position of Prime Minister, Greece's head of government, belongs to the current leader of the political party that can obtain a vote of confidence
by the Parliament. The President of the Republic formally appoints the Prime Minister and, on his recommendation, appoints and dismisses the other members of
the Cabinet.
</item 33>

<item 34>
Estonia
Estonia is a parliamentary representative democratic republic in which the Prime Minister of Estonia is the head of government and which includes a multi-party
system. The political culture is stable in Estonia, where power is held between two and three parties that have been in politics for a long time. This situation
is similar to other countries in Northern Europe. The former Prime Minister of Estonia, Andrus Ansip, is also Europe's longest-serving Prime Minister (from 2005
until 2014). The current Estonian Prime Minister is Taavi Rõivas, who is the former Minister of Social Affairs and the head of the Estonian Reform Party.
</item 34>

<item 35>
Scottish Parliament
Committees comprise a small number of MSPs, with membership reflecting the balance of parties across Parliament. There are different committees with their
functions set out in different ways. Mandatory Committees are committees which are set down under the Scottish Parliament's standing orders, which govern their
remits and proceedings. The current Mandatory Committees in the fourth Session of the Scottish Parliament are: Public Audit; Equal Opportunities; European and
External Relations; Finance; Public Petitions; Standards, Procedures and Public Appointments; and Delegated Powers and Law Reform.
</item 35>

<item 36>
Germany
Germany has a network of 227 diplomatic missions abroad and maintains relations with more than 190 countries. As of 2011, Germany is the largest contributor to
the budget of the European Union (providing 20%) and the third largest contributor to the UN (providing 8%). Germany is a member of NATO, the OECD, the G8, the
G20, the World Bank and the IMF. It has played an influential role in the European Union since its inception and has maintained a strong alliance with France
and all neighbouring countries since 1990. Germany promotes the creation of a more unified European political, economic and security apparatus.The development
policy of Germany is an independent area of foreign policy. It is formulated by the Federal Ministry for Economic Cooperation and Development and carried out by
the implementing organisations. The German government sees development policy as a joint responsibility of the international community.
</item 36>

<item 37>
European Union law
While constitutional law concerns the European Union's governance structure, administrative law binds EU institutions and member states to follow the law. Both
member states and the Commission have a general legal right or "standing" (locus standi) to bring claims against EU institutions and other member states for
breach of the treaties. From the EU's foundation, the Court of Justice also held that the Treaties allowed citizens or corporations to bring claims against EU
and member state institutions for violation of the Treaties and Regulations, if they were properly interpreted as creating rights and obligations. However,
under Directives, citizens or corporations were said in 1986 to not be allowed to bring claims against other non-state parties. This meant courts of member
states were not bound to apply an EU law where a national rule conflicted, even though the member state government could be sued, if it would impose an
obligation on another citizen or corporation. These rules on "direct effect" limit the extent to which member state courts are bound to administer EU law. All
actions by EU institutions can be subject to judicial review, and judged by standards of proportionality, particularly where general principles of law, or
fundamental rights are engaged.
</item 37>

<item 38>
President of the European Parliament
President of the European Parliament Logo of the Parliament Flag of the EU Incumbent Antonio Tajani since 17 January 2017 European Parliament Institutions of
the European Union Style Mr. President (When addressed in the Parliament) Status Presiding officer Member of European Parliament Residence Louise Weiss building
Seat Strasbourg, France Appointer European Parliament Term length Two years and six months, renewable once Inaugural holder Paul Henri Spaak / Robert Schuman
Formation 1952 / 1958 Deputy Vice President of the European Parliament Website europarl.europa.eu
</item 38>

<item 39>
European Union law
It appoints the Commissioners and the board of the European Central Bank. The European Court of Justice is the supreme judicial body which interprets EU law,
and develops it through precedent. The Court can review the legality of the EU institutions' actions, in compliance with the Treaties. It can also decide upon
claims for breach of EU laws from member states and citizens.
</item 39>

<item 40>
European Central Bank
The European Central Bank had stepped up the buying of member nations debt. In response to the crisis of 2010, some proposals have surfaced for a collective
European bond issue that would allow the central bank to purchase a European version of US Treasury bills. To make European sovereign debt assets more similar
to a US Treasury, a collective guarantee of the member states' solvency would be necessary.[b] But the German government has resisted this proposal, and other
analyses indicate that "the sickness of the euro" is due to the linkage between sovereign debt and failing national banking systems. If the European central
bank were to deal directly with failing banking systems sovereign debt would not look as leveraged relative to national income in the financially weaker member
states.
</item 40>

<item 41>
Augusto Graziani
Augusto Graziani (4 May 1933 – 5 January 2014) was an Italian economist, Professor in Political Economy at University la Sapienza, most known for his
contribution to monetary economics in founding monetary circuit theory.
</item 41>

<item 42>
Federal Reserve Board of Governors
The Board of Governors of the Federal Reserve System, commonly known as the Federal Reserve Board, is the main governing body of the Federal Reserve System. It
is charged with overseeing the Federal Reserve Banks and with helping implement monetary policy of the United States. Governors are appointed by the President
of the United States and confirmed by the Senate for staggered 14 - year terms.
</item 42>

<item 43>
European Central Bank
However, if the debt rescheduling causes losses on loans held by European banks, it weakens the private banking system, which then puts pressure on the central
bank to come to the aid of those banks. Private-sector bond holders are an integral part of the public and private banking system. Another possible response is
for wealthy member countries to guarantee or purchase the debt of countries that have defaulted or are likely to default. This alternative requires that the tax
revenues and credit of the wealthy member countries be used to refinance the previous borrowing of the weaker member countries, and is politically
controversial.
</item 43>

<item 44>
Czech language
Czech, the official language of the Czech Republic (a member of the European Union since 2004), is one of the EU's official languages and the 2012 Eurobarometer
survey found that Czech was the foreign language most often used in Slovakia. Economist Jonathan van Parys collected data on language knowledge in Europe for
the 2012 European Day of Languages. The five countries with the greatest use of Czech were the Czech Republic (98.77 percent), Slovakia (24.86 percent),
Portugal (1.93 percent), Poland (0.98 percent) and Germany (0.47 percent).
</item 44>

<item 45>
Office of National Drug Control Policy
Office of National Drug Control Policy Agency overview Formed October 27, 1986; 30 years ago (1986 - 10 - 27) Headquarters Washington, D.C., U.S. Annual budget
$31.4 billion Agency executive Richard Baum (Acting), Director Parent agency Executive Office of the President Website
usa.gov/federal-agencies/office-of-national-drug-control-policy
</item 45>

<item 46>
Federal Reserve
The U.S. Congress established three key objectives for monetary policy in the Federal Reserve Act: maximizing employment, stabilizing prices, and moderating
long - term interest rates. The first two objectives are sometimes referred to as the Federal Reserve's dual mandate. Its duties have expanded over the years,
and currently also include supervising and regulating banks, maintaining the stability of the financial system, and providing financial services to depository
institutions, the U.S. government, and foreign official institutions. The Fed conducts research into the economy and provides numerous publications, such as the
Beige Book and the FRED database.
</item 46>

<item 47>
Corina Crețu
Corina Crețu (born June 24, 1967 in Bucharest) is a Romanian politician and the incumbent European Commissioner for Regional Policy. Crețu is a member of the
Romanian PRO Romania and former Member of the European Parliament (sitting with the Progressive Alliance of Socialists and Democrats). Between June 2014 and
October 2014, she served as a Vice-President of the European Parliament.
</item 47>

<item 48>
European Union law
The remedy for a claimant where there has been a breach of the law is often monetary damages, but courts can also require specific performance or will grant an
injunction, in order to ensure the law is effective as possible.
</item 48>

<item 49>
Economic Outlook
Economic Outlook is a quarterly academic journal published by Wiley-Blackwell on behalf of Oxford Economics. The journal was established in 1977. "Economic
Outlook" is a report detailing the forecast over the next five years for all United Kingdom macroeconomic indicators. The journal analyzes UK sectors such as
fiscal policy, the housing market, monetary policy, prices and wages, the labor market, economic activity and consumer demand, among other sectors. "Economic
Outlook" also features regular Feature Articles as well as a general economic assessment and overview of the United States, European and Japanese economies.
</item 49>

<item 50>
Friedrich Hayek
Hayek's principal investigations in economics concerned capital, money, and the business cycle. Mises had earlier applied the concept of marginal utility to the
value of money in his Theory of Money and Credit (1912), in which he also proposed an explanation for "industrial fluctuations" based on the ideas of the old
British Currency School and of Swedish economist Knut Wicksell. Hayek used this body of work as a starting point for his own interpretation of the business
cycle, elaborating what later became known as the "Austrian Theory of the Business Cycle". Hayek spelled out the Austrian approach in more detail in his book,
published in 1929, an English translation of which appeared in 1933 as Monetary Theory and the Trade Cycle. There he argued for a monetary approach to the
origins of the cycle. In his Prices and Production (1931), Hayek argued that the business cycle resulted from the central bank's inflationary credit expansion
and its transmission over time, leading to a capital misallocation caused by the artificially low interest rates. Hayek claimed that "the past instability of
the market economy is the consequence of the exclusion of the most important regulator of the market mechanism, money, from itself being regulated by the market
process".
</item 50>
=== END ITEM id=2b424ac5fa9212de ===

=== ITEM id=b757db5bc0c4d871 ===
Gold sentences and facts:
Sentence 0: State of Maine État de Maine (French) Flag Seal Nickname (s): ``The Pine Tree State ''`` Vacationland'' Motto (s): ``Dirigo ''(Latin for`` I lead'', ``I guide '', or`` I direct'') State song (s): ``State of Maine Song ''Official language None Spoken languages English: 92% French: 5% Other: ≤ 3% Demonym Mainer Capital Augusta Largest city Portland Largest metro Greater Portland Area Ranked 39th Total 35,385 sq mi (91,646 km) Width 210 miles (338 km) Length 320 miles (515 km)% water 13.5 Latitude 42 ° 58 ′ N to 47 ° 28 ′ N Longitude 66 ° 57 ′ W to 71 ° 5 ′ W Population Ranked 42nd Total 1,335,907 (2017 est.) Density 43.0 / sq mi (16.6 / km) Ranked 38th Median household income $50,756 (40th) Elevation Highest point Mount Katahdin 5,270 ft (1606.4 m) Mean 600 ft (180 m) Lowest point Atlantic Ocean Sea level Before statehood District of Maine (Massachusetts) Admission to Union March 15, 1820 (23rd) Governor Paul LePage (R) President of the Senate Michael Thibodeau (R) Legislature Maine Legislature Upper house Senate Lower house House of Representatives U.S. Senators Susan Collins (R) Angus King (I) U.S. House delegation Chellie Pingree (D) Bruce Poliquin (R) (list) Time zone Eastern: UTC − 5 / − 4 ISO 3166 US - ME Abbreviations ME, Me. Website www.maine.gov
  Fact 0.0: The State of Maine's nicknames are 'The Pine Tree State' and 'Vacationland'.
  Fact 0.1: The motto of the State of Maine is 'Dirigo' (Latin for 'I lead', 'I guide', or 'I direct').
  Fact 0.2: The State of Maine has a state song called 'State of Maine Song'.
  Fact 0.3: The State of Maine has no official language.
  Fact 0.4: The spoken languages of the State of Maine are English (92%), French (5%), and other (3% or less).
  Fact 0.5: The demonym of the State of Maine is Mainer.
  Fact 0.6: The capital of the State of Maine is Augusta.
  Fact 0.7: The largest city of the State of Maine is Portland.
  Fact 0.8: The largest metro area of the State of Maine is the Greater Portland Area.
  Fact 0.9: The State of Maine is ranked 39th in total area, at 35,385 sq mi (91,646 km).
  Fact 0.10: The State of Maine is 210 miles (338 km) wide.
  Fact 0.11: The State of Maine is 320 miles (515 km) long.
  Fact 0.12: Water covers 13.5% of the State of Maine.
  Fact 0.13: The State of Maine lies between latitudes 42°58′N and 47°28′N.
  Fact 0.14: The State of Maine lies between longitudes 66°57′W and 71°5′W.
  Fact 0.15: The State of Maine is ranked 42nd in population, with a total of 1,335,907 (2017 est.).
  Fact 0.16: The population density of the State of Maine is 43.0 per sq mi (16.6 per km), ranked 38th.
  Fact 0.17: The median household income of the State of Maine is $50,756, ranked 40th.
  Fact 0.18: The highest point in the State of Maine is Mount Katahdin, at 5,270 ft (1606.4 m).
  Fact 0.19: The mean elevation of the State of Maine is 600 ft (180 m).
  Fact 0.20: The lowest point in the State of Maine is the Atlantic Ocean at sea level.
  Fact 0.21: Before statehood, Maine was the District of Maine (Massachusetts).
  Fact 0.22: The State of Maine was admitted to the Union on March 15, 1820, as the 23rd state.
  Fact 0.23: The governor of the State of Maine is Paul LePage (R).
  Fact 0.24: The President of the Maine Senate is Michael Thibodeau (R).
  Fact 0.25: The Maine Legislature has an upper house, the Senate, and a lower house, the House of Representatives.
  Fact 0.26: The U.S. Senators from Maine are Susan Collins (R) and Angus King (I).
  Fact 0.27: The U.S. House delegation from Maine includes Chellie Pingree (D) and Bruce Poliquin (R).
  Fact 0.28: The State of Maine is in the Eastern time zone, UTC −5 / −4.
  Fact 0.29: The ISO 3166 code for the State of Maine is US-ME.
  Fact 0.30: The abbreviations for the State of Maine are ME and Me.
  Fact 0.31: The website for the State of Maine is www.maine.gov.
Sentence 1: The plot follows the Christmas holiday misadventures of the Stone family in a small New England town when the eldest son, played by Mulroney, brings his uptight girlfriend (played by Parker) home with the intention of proposing to her with a cherished heirloom ring. Overwhelmed by the hostile reception, she begs her sister to join her for emotional support, triggering further complications.
  Fact 1.0: The plot follows the Christmas holiday misadventures of the Stone family in a small New England town.
  Fact 1.1: In the plot, the eldest son, played by Mulroney, brings his uptight girlfriend (played by Parker) home with the intention of proposing to her with a cherished heirloom ring.
  Fact 1.2: The girlfriend is overwhelmed by the hostile reception.
  Fact 1.3: The girlfriend begs her sister to join her for emotional support.
  Fact 1.4: The sister joining the girlfriend triggers further complications.
Sentence 2: The states of New England have a combined area of 71,991.8 square miles (186,458 km), making the region slightly larger than the state of Washington and larger than England. Maine alone constitutes nearly one - half of the total area of New England, yet is only the 39th - largest state, slightly smaller than Indiana. The remaining states are among the smallest in the U.S., including the smallest state -- Rhode Island.
  Fact 2.0: The states of New England have a combined area of 71,991.8 square miles (186,458 km).
  Fact 2.1: New England is slightly larger than the state of Washington.
  Fact 2.2: New England is larger than England.
  Fact 2.3: Maine alone constitutes nearly one-half of the total area of New England.
  Fact 2.4: Maine is only the 39th-largest state.
  Fact 2.5: Maine is slightly smaller than Indiana.
  Fact 2.6: The remaining New England states are among the smallest in the U.S.
  Fact 2.7: The smallest state, Rhode Island, is among the remaining New England states.

Retrieved items:
<item 1>
Boston
Boston is an intellectual, technological, and political center but has lost some important regional institutions, including the acquisition of The Boston Globe
by The New York Times, and the loss to mergers and acquisitions of local financial institutions such as FleetBoston Financial, which was acquired by
Charlotte-based Bank of America in 2004. Boston-based department stores Jordan Marsh and Filene's have both been merged into the Cincinnati–based Macy's. Boston
has experienced gentrification in the latter half of the 20th century, with housing prices increasing sharply since the 1990s. Living expenses have risen, and
Boston has one of the highest costs of living in the United States, and was ranked the 129th most expensive major city in the world in a 2011 survey of 214
cities. Despite cost of living issues, Boston ranks high on livability ratings, ranking 36th worldwide in quality of living in 2011 in a survey of 221 major
cities.
</item 1>

<item 2>
Area codes 978 and 351
Area code 978 was created as a split from area code 508 on September 1, 1997 and covers north central and most of northeastern Massachusetts (LATA code 128).
Use of 978 became mandatory February 1, 1998. Prior to when this area was served by 508 (July 1988), it was served only by the 617 area code, along with the
rest of the eastern two - thirds of the state. 351 has been sharing the service area since May 2, 2001. Since then, 10 digit local dialing is mandatory.
</item 2>

<item 3>
Boston
A global city, Boston is placed among the top 30 most economically powerful cities in the world. Encompassing $363 billion, the Greater Boston metropolitan area
has the sixth-largest economy in the country and 12th-largest in the world.
</item 3>

<item 4>
New Haven, Connecticut
The U.S. Census Bureau reports a 2010 population of 129,779, with 47,094 households and 25,854 families within the city of New Haven. The population density is
6,859.8 people per square mile (2,648.6/km²). There are 52,941 housing units at an average density of 2,808.5 per square mile (1,084.4/km²). The racial makeup
of the city is 42.6% White, 35.4% African American, 0.5% Native American, 4.6% Asian, 0.1% Pacific Islander, 12.9% from other races, and 3.9% from two or more
races. Hispanic or Latino residents of any race were 27.4% of the population. Non-Hispanic Whites were 31.8% of the population in 2010, down from 69.6% in 1970.
The city's demography is shifting rapidly: New Haven has always been a city of immigrants and currently the Latino population is growing rapidly.
</item 4>

<item 5>
Maine
Density 43.0 / sq mi (16.6 / km) Ranked 38th Median household income $50,756 (40th) Elevation Highest point Mount Katahdin 5,270 ft (1606.4 m) Mean 600 ft (180
m) Lowest point Atlantic Ocean Sea level Before statehood District of Maine (Massachusetts) Admission to Union March 15, 1820 (23rd) Governor Paul LePage (R)
President of the Senate Michael Thibodeau (R) Legislature Maine Legislature Upper house Senate Lower house House of Representatives U.S. Senators Susan Collins
(R) Angus King (I) U.S. House delegation Chellie Pingree (D) Bruce Poliquin (R) (list) Time zone Eastern: UTC − 5 / − 4 ISO 3166 US - ME Abbreviations ME, Me.
Website www.maine.gov
</item 5>

<item 6>
Boston
According to a 2014 study by the Pew Research Center, 57% of the population of the city identified themselves as Christians, with 25% professing attendance at a
variety of churches that could be considered Protestant, and 29% professing Roman Catholic beliefs. while 33% claim no religious affiliation. The same study
says that other religions (including Judaism, Buddhism, Islam, and Hinduism) collectively make up about 10% of the population.
</item 6>

<item 7>
New England
The states of New England have a combined area of 71,991.8 square miles (186,458 km), making the region slightly larger than the state of Washington and larger
than England. Maine alone constitutes nearly one - half of the total area of New England, yet is only the 39th - largest state, slightly smaller than Indiana.
The remaining states are among the smallest in the U.S., including the smallest state -- Rhode Island.
</item 7>

<item 8>
List of states and territories of the United States by population
As of April 1, 2010, the date of the 2010 United States Census, the nine most populous U.S. states contain slightly more than half of the total population. The
25 least populous states contain less than one - sixth of the total population. California, the most populous state, contains more people than the 21 least
populous states combined.
</item 8>

<item 9>
The Family Stone
The plot follows the Christmas holiday misadventures of the Stone family in a small New England town when the eldest son, played by Mulroney, brings his uptight
girlfriend (played by Parker) home with the intention of proposing to her with a cherished heirloom ring. Overwhelmed by the hostile reception, she begs her
sister to join her for emotional support, triggering further complications.
</item 9>

<item 10>
Boston
Boston (pronounced i/ˈbɒstən/) is the capital and largest city of the Commonwealth of Massachusetts in the United States. Boston also served as the historic
county seat of Suffolk County until Massachusetts disbanded county government in 1999. The city proper covers 48 square miles (124 km2) with an estimated
population of 655,884 in 2014, making it the largest city in New England and the 24th largest city in the United States. The city is the economic and cultural
anchor of a substantially larger metropolitan area called Greater Boston, home to 4.7 million people and the tenth-largest metropolitan statistical area in the
country. Greater Boston as a commuting region is home to 8.1 million people, making it the sixth-largest combined statistical area in the United States.
</item 10>
=== END ITEM id=b757db5bc0c4d871 ===

=== ITEM id=f6ddd122c9d29aa4 ===
Gold sentences and facts:
Sentence 0: The Senate is currently composed of 51 Republicans, 47 Democrats, and 2 independents, both of whom caucus with the Democrats.
  Fact 0.0: The Senate is currently composed of 51 Republicans.
  Fact 0.1: The Senate is currently composed of 47 Democrats.
  Fact 0.2: The Senate is currently composed of 2 independents.
  Fact 0.3: Both independents caucus with the Democrats.
Sentence 1: The heads of the executive departments and all other federal agency heads are nominated by the President and then presented to the Senate for confirmation or rejection by a simple majority (although before the use of the ``nuclear option ''during the 113th US Congress, they could have been blocked by filibuster, requiring cloture to be invoked by ​ ⁄ supermajority to further consideration). If approved, they receive their commission scroll, are sworn in and then begin their duties.
  Fact 1.0: The heads of the executive departments are nominated by the President.
  Fact 1.1: All other federal agency heads are nominated by the President.
  Fact 1.2: Nominees are presented to the Senate for confirmation or rejection by a simple majority.
  Fact 1.3: Before the use of the "nuclear option" during the 113th US Congress, nominees could have been blocked by filibuster.
  Fact 1.4: Before the use of the "nuclear option" during the 113th US Congress, cloture had to be invoked by a supermajority to further consideration.
  Fact 1.5: If approved, nominees receive their commission scroll, are sworn in, and then begin their duties.
Sentence 2: Republicans regained control of the chamber they had lost in the 2006 midterm elections, picking up a net total of 63 seats and erasing the gains Democrats made in 2006 and 2008. Although the sitting U.S. President's party usually loses seats in a midterm election, the 2010 election resulted in the highest loss of a party in a House midterm election since 1938, and the largest House swing since 1948. This also happened to be the Republicans' largest gain in House seats since 1938. Republicans gained the most in New York state where they picked up six seats, defeating five incumbents and winning an open Democratic district. The heavy Democratic Party losses were attributed to anger with President Obama, opposition to the Affordable Care Act, large budget deficits and the weak economy. This was also the third consecutive midterm election in a president's first term where the Republican Party has made gains in the House of Representatives, as well as the second consecutive midterm election where party control of the said chamber changed hands. Notable freshmen included future Senators Cory Gardner, Todd Young, James Lankford, and Tim Scott, future Governor of Delaware John Carney, future Director of the Office of Management and Budget Mick Mulvaney, future Secretary of State Mike Pompeo, future Lieutenant Governor of Arkansas Tim Griffin, and future Louisiana Attorney General Jeff Landry.
  Fact 2.0: Republicans regained control of the House that they had lost in the 2006 midterm elections.
  Fact 2.1: Republicans picked up a net total of 63 seats in the 2010 election.
  Fact 2.2: The 2010 election erased the gains Democrats made in 2006 and 2008.
  Fact 2.3: The sitting US President's party usually loses seats in a midterm election.
  Fact 2.4: The 2010 election resulted in the highest loss of a party in a House midterm election since 1938.
  Fact 2.5: The 2010 election produced the largest House swing since 1948.
  Fact 2.6: The 2010 election was the Republicans' largest gain in House seats since 1938.
  Fact 2.7: Republicans gained the most in New York state, where they picked up six seats.
  Fact 2.8: In New York, Republicans defeated five incumbents.
  Fact 2.9: In New York, Republicans won an open Democratic district.
  Fact 2.10: The heavy Democratic losses were attributed to anger with President Obama.
  Fact 2.11: The heavy Democratic losses were attributed to opposition to the Affordable Care Act.
  Fact 2.12: The heavy Democratic losses were attributed to large budget deficits and the weak economy.
  Fact 2.13: 2010 was the third consecutive midterm election in a president's first term where the Republican Party made gains in the House of Representatives.
  Fact 2.14: 2010 was the second consecutive midterm election where party control of the House changed hands.
  Fact 2.15: Cory Gardner, Todd Young, James Lankford, and Tim Scott were notable freshmen who were future Senators.
  Fact 2.16: John Carney was a notable freshman who was the future Governor of Delaware.
  Fact 2.17: Mick Mulvaney was a notable freshman who was the future Director of the Office of Management and Budget.
  Fact 2.18: Mike Pompeo was a notable freshman who was the future Secretary of State.
  Fact 2.19: Tim Griffin was a notable freshman who was the future Lieutenant Governor of Arkansas.
  Fact 2.20: Jeff Landry was a notable freshman who was the future Louisiana Attorney General.

Retrieved items:
<item 1>
110th United States Congress
The Democratic Party controlled a majority in both chambers for the first time since the end of the 103rd Congress in 1995. Although the Democrats held fewer
than 50 Senate seats, they had an operational majority because the two independent senators caucused with the Democrats for organizational purposes. No
Democratic - held seats had fallen to the Republican Party in the 2006 elections. Democrat Nancy Pelosi became the first woman Speaker of the House. The House
also received the first Muslim (Keith Ellison) and Buddhist (Hank Johnson and Mazie Hirono) members of Congress.
</item 1>

<item 2>
Cabinet of the United States
The heads of the executive departments and all other federal agency heads are nominated by the President and then presented to the Senate for confirmation or
rejection by a simple majority (although before the use of the ``nuclear option ''during the 113th US Congress, they could have been blocked by filibuster,
requiring cloture to be invoked by ​ ⁄ supermajority to further consideration). If approved, they receive their commission scroll, are sworn in and then begin
their duties.
</item 2>

<item 3>
Party leaders of the United States Senate
The Constitution designates the Vice President of the United States as President of the United States Senate. The Constitution also calls for a President pro
tempore to serve as the leader of the body when the President of the Senate (the Vice President) is absent. In practice, neither the Vice President nor the
President pro tempore -- customarily the most senior (longest - serving) Senator in the majority party -- actually presides over the Senate on a daily basis;
that task is given to junior Senators of the majority party. Since the Vice President may be of a different party than the majority and is not a member subject
to discipline, the rules of procedure of the Senate give the presiding officer very little power and none beyond the presiding role. For these reasons, it is
the Majority Leader who, in practice, manages the Senate. This is in contrast to the House of Representatives where the elected Speaker of the House has a great
deal of discretionary power and generally presides over votes on bills.
</item 3>

<item 4>
Party leaders of the United States Senate
The Senate Majority and Minority Leaders are two United States Senators and members of the party leadership of the United States Senate. These leaders serve as
the chief Senate spokespeople for the political parties respectively holding the majority and the minority in the United States Senate, and manage and schedule
the legislative and executive business of the Senate. They are elected to their positions in the Senate by their respective party caucuses, the Senate
Democratic Caucus and the Senate Republican Conference.
</item 4>

<item 5>
Party leaders of the United States Senate
The Senate is currently composed of 51 Republicans, 47 Democrats, and 2 independents, both of whom caucus with the Democrats.
</item 5>

<item 6>
Graph query row:
entity: 2006 elections
date: November 7, 2006
</item 6>

<item 7>
Political party
with power split between Democrats and Republicans. Still coalition governments struggle, sometimes for years, to change policy and often fail altogether, post
World War II France and Italy being prime examples. When one party in a two-party system controls all elective branches, however, policy changes can be both
swift and significant. Democrats Woodrow Wilson, Franklin Roosevelt and Lyndon Johnson were beneficiaries of such fortuitous circumstances, as were Republicans
as far removed in time as Abraham Lincoln and Ronald Reagan. Barack Obama briefly had such an advantage between 2009 and 2011.
</item 7>

<item 8>
United States House of Representatives
The presiding officer is the Speaker of the House, who is elected by the members thereof and is therefore traditionally the leader of the controlling party. He
or she and other floor leaders are chosen by the Democratic Caucus or the Republican Conference, depending on whichever party has more voting members. The House
meets in the south wing of the United States Capitol.
</item 8>

<item 9>
Party leaders of the United States House of Representatives
Party leaders and whips of the United States House of Representatives, also known as floor leaders, are elected by their respective parties in a closed - door
caucus by secret ballot. With the Republicans holding a majority of seats and the Democrats holding a minority, the current leaders are: Majority Leader Kevin
McCarthy, Majority Whip Steve Scalise, Minority Leader Nancy Pelosi, and Minority Whip Steny Hoyer.
</item 9>

<item 10>
Party leaders of the United States House of Representatives
In addition, the minority leader has a number of other institutional functions. For instance, the minority leader is sometimes statutorily authorized to appoint
individuals to certain federal entities; he or she and the majority leader each name three Members to serve as Private Calendar objectors; he or she is
consulted with respect to reconvening the House per the usual formulation of conditional concurrent adjournment resolutions; he or she is a traditional member
of the House Office Building Commission; he or she is a member of the United States Capitol Preservation Commission; and he or she may, after consultation with
the Speaker, convene an early organizational party caucus or conference. Informally, the minority leader maintains ties with majority party leaders to learn
about the schedule and other House matters and forges agreements or understandings with them insofar as feasible.
</item 10>
=== END ITEM id=f6ddd122c9d29aa4 ===
