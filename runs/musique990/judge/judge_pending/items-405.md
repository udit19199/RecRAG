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

=== ITEM id=7f6ae278bd13805e ===
Gold sentences and facts:
Sentence 0: The Executive Board is responsible for the implementation of monetary policy (defined by the Governing Council) and the day-to-day running of the bank. It can issue decisions to national central banks and may also exercise powers delegated to it by the Governing Council. It is composed of the President of the Bank (currently Mario Draghi), the Vice-President (currently Vitor Constâncio) and four other members. They are all appointed for non-renewable terms of eight years. They are appointed "from among persons of recognised standing and professional experience in monetary or banking matters by common accord of the governments of the Member States at the level of Heads of State or Government, on a recommendation from the Council, after it has consulted the European Parliament and the Governing Council of the ECB". The Executive Board normally meets every Tuesday.
  Fact 0.0: The Executive Board is responsible for the implementation of monetary policy, as defined by the Governing Council.
  Fact 0.1: The Executive Board is responsible for the day-to-day running of the bank.
  Fact 0.2: The Executive Board can issue decisions to national central banks.
  Fact 0.3: The Executive Board may exercise powers delegated to it by the Governing Council.
  Fact 0.4: The Executive Board is composed of the President of the Bank (currently Mario Draghi).
  Fact 0.5: The Executive Board is composed of the Vice-President (currently Vitor Constâncio).
  Fact 0.6: The Executive Board is composed of four other members.
  Fact 0.7: All Executive Board members are appointed for non-renewable terms of eight years.
  Fact 0.8: Executive Board members are appointed from among persons of recognised standing and professional experience in monetary or banking matters.
  Fact 0.9: Executive Board members are appointed by common accord of the governments of the Member States at the level of Heads of State or Government.
  Fact 0.10: Executive Board members are appointed on a recommendation from the Council, after it has consulted the European Parliament and the Governing Council of the ECB.
  Fact 0.11: The Executive Board normally meets every Tuesday.
Sentence 1: The European Central Bank (ECB; German: Europäische Zentralbank (EZB), French: Banque centrale européenne (BCE)) is the central bank for the euro and administers monetary policy of the eurozone, which consists of 19 EU member states and is one of the largest currency areas in the world. It is one of the world's most important central banks and is one of the seven institutions of the European Union (EU) listed in the Treaty on European Union (TEU). The capital stock of the bank is owned by the central banks of all 28 EU member states. The Treaty of Amsterdam established the bank in 1998, and it is headquartered in Frankfurt, Germany. As of 2015 the President of the ECB is Mario Draghi, former governor of the Bank of Italy, former member of the World Bank, and former managing director of the Goldman Sachs international division (2002 -- 2005). The bank primarily occupied the Eurotower prior to, and during, the construction of the new headquarters.
  Fact 1.0: The European Central Bank (ECB) is the central bank for the euro.
  Fact 1.1: The ECB administers monetary policy of the eurozone.
  Fact 1.2: The eurozone consists of 19 EU member states.
  Fact 1.3: The eurozone is one of the largest currency areas in the world.
  Fact 1.4: The ECB is one of the world's most important central banks.
  Fact 1.5: The ECB is one of the seven institutions of the European Union listed in the Treaty on European Union (TEU).
  Fact 1.6: The capital stock of the ECB is owned by the central banks of all 28 EU member states.
  Fact 1.7: The Treaty of Amsterdam established the ECB in 1998.
  Fact 1.8: The ECB is headquartered in Frankfurt, Germany.
  Fact 1.9: As of 2015, the President of the ECB is Mario Draghi.
  Fact 1.10: Mario Draghi is former governor of the Bank of Italy.
  Fact 1.11: Mario Draghi is former member of the World Bank.
  Fact 1.12: Mario Draghi is former managing director of the Goldman Sachs international division (2002-2005).
  Fact 1.13: The ECB primarily occupied the Eurotower prior to, and during, the construction of the new headquarters.

Retrieved items:
<item 1>
Giuseppe Pella
Giuseppe Pella (18 April 1902 – 31 May 1981) was an Italian Christian Democratic politician who served as the 31st Prime Minister of Italy from 1953 to 1954. He
was also President of the European Parliament from 1954 to 1956 after the death of Alcide De Gasperi. His economic and monetary policies in the ministry of
finance based Italian reconstruction solidly on the best liberal traditions of Western capitalism.
</item 1>

<item 2>
European Central Bank
The Executive Board is responsible for the implementation of monetary policy (defined by the Governing Council) and the day-to-day running of the bank. It can
issue decisions to national central banks and may also exercise powers delegated to it by the Governing Council. It is composed of the President of the Bank
(currently Mario Draghi), the Vice-President (currently Vitor Constâncio) and four other members. They are all appointed for non-renewable terms of eight years.
They are appointed "from among persons of recognised standing and professional experience in monetary or banking matters by common accord of the governments of
the Member States at the level of Heads of State or Government, on a recommendation from the Council, after it has consulted the European Parliament and the
Governing Council of the ECB". The Executive Board normally meets every Tuesday.
</item 2>

<item 3>
Scottish Parliament
Several procedures enable the Scottish Parliament to scrutinise the Government. The First Minister or members of the cabinet can deliver statements to
Parliament upon which MSPs are invited to question. For example, at the beginning of each parliamentary year, the First Minister delivers a statement to the
chamber setting out the Government's legislative programme for the forthcoming year. After the statement has been delivered, the leaders of the opposition
parties and other MSPs question the First Minister on issues related to the substance of the statement.
</item 3>

<item 4>
Scottish Parliament
The debating chamber of the Scottish Parliament has seating arranged in a hemicycle, which reflects the desire to encourage consensus amongst elected members.
There are 131 seats in the debating chamber. Of the total 131 seats, 129 are occupied by the Parliament's elected MSPs and 2 are seats for the Scottish Law
Officers – the Lord Advocate and the Solicitor General for Scotland, who are not elected members of the Parliament but are members of the Scottish Government.
As such the Law Officers may attend and speak in the plenary meetings of the Parliament but, as they are not elected MSPs, cannot vote. Members are able to sit
anywhere in the debating chamber, but typically sit in their party groupings. The First Minister, Scottish cabinet ministers and Law officers sit in the front
row, in the middle section of the chamber. The largest party in the Parliament sits in the middle of the semicircle, with opposing parties on either side. The
Presiding Officer, parliamentary clerks and officials sit opposite members at the front of the debating chamber.
</item 4>

<item 5>
Friedrich Hayek
During Hayek's years at the University of Vienna, Carl Menger's work on the explanatory strategy of social science and Friedrich von Wieser's commanding
presence in the classroom left a lasting influence on him. Upon the completion of his examinations, Hayek was hired by Ludwig von Mises on the recommendation of
Wieser as a specialist for the Austrian government working on the legal and economic details of the Treaty of Saint Germain. Between 1923 and 1924 Hayek worked
as a research assistant to Prof. Jeremiah Jenks of New York University, compiling macroeconomic data on the American economy and the operations of the US
Federal Reserve.
</item 5>

<item 6>
United Nations Security Council veto power
The United Nations Security Council ``veto power ''refers to the power of the permanent members of the United Nations Security Council to veto any``
substantive'' resolution. A permanent member's abstention or absence does not prevent a draft resolution from being adopted. However, the veto power does not
apply to ``procedural ''votes, as determined by the permanent members themselves. A permanent member can also block the selection of a Secretary - General,
although a formal veto is unnecessary since the vote is taken behind closed doors.
</item 6>

<item 7>
Czech language
Czech, the official language of the Czech Republic (a member of the European Union since 2004), is one of the EU's official languages and the 2012 Eurobarometer
survey found that Czech was the foreign language most often used in Slovakia. Economist Jonathan van Parys collected data on language knowledge in Europe for
the 2012 European Day of Languages. The five countries with the greatest use of Czech were the Czech Republic (98.77 percent), Slovakia (24.86 percent),
Portugal (1.93 percent), Poland (0.98 percent) and Germany (0.47 percent).
</item 7>

<item 8>
Iran
The President is responsible for the implementation of the Constitution and for the exercise of executive powers, except for matters directly related to the
Supreme Leader, who has the final say in all matters. The President appoints and supervises the Council of Ministers, coordinates government decisions, and
selects government policies to be placed before the legislature. Eight Vice-Presidents serve under the President, as well as a cabinet of twenty-two ministers,
who must all be approved by the legislature.
</item 8>

<item 9>
President of Sierra Leone
As the head of the executive branch of the Sierra Leone government, the president implements laws passed by parliament. The president has influence, especially
over members of the party of the President in the legislative branch of Parliament. The president constitutionally appoints judges of the Sierra Leone Judicial
branch, including judges of the high court, the court of appeals and the Supreme Court. The president heads a Cabinet of ministers, which must be approved by
the Parliament. The president is the most famous, the most powerful, and the most influential person in the Government of Sierra Leone. The President of Sierra
Leone is addressed as His Excellency. The current President of Sierra Leone is Rt. Brigadier Julius Maada Bio.
</item 9>

<item 10>
History of the euro
The euro came into existence on 1 January 1999, although it had been a goal of the European Union (EU) and its predecessors since the 1960s. After tough
negotiations, particularly due to opposition from the United Kingdom, the Maastricht Treaty entered into force in 1993 with the goal of creating an economic and
monetary union by 1999 for all EU states except the UK and Denmark (even though Denmark has a fixed exchange rate policy with the euro).
</item 10>

<item 11>
United States House of Representatives
The presiding officer is the Speaker of the House, who is elected by the members thereof and is therefore traditionally the leader of the controlling party. He
or she and other floor leaders are chosen by the Democratic Caucus or the Republican Conference, depending on whichever party has more voting members. The House
meets in the south wing of the United States Capitol.
</item 11>

<item 12>
First Rutte cabinet
The First Rutte cabinet, also called the Rutte–Verhagen cabinet was the cabinet of the Netherlands from 14 October 2010 until 5 November 2012. The cabinet was
formed by the political parties People's Party for Freedom and Democracy (VVD) and the Christian Democratic Appeal (CDA) after the election of 2010. The
right-wing cabinet was a minority government in the House of Representatives but was supported by the Party for Freedom (PVV) for a majority. It was the first
of three cabinets of Mark Rutte, the Leader of the People's Party for Freedom and Democracy as Prime Minister, with Maxime Verhagen the Leader of the Christian
Democratic Appeal serving as Deputy Prime Minister.
</item 12>

<item 13>
Portugal
The Bologna process has been adopted, since 2006, by Portuguese universities and poly-technical institutes. Higher education in state-run educational
establishments is provided on a competitive basis, a system of numerus clausus is enforced through a national database on student admissions. However, every
higher education institution offers also a number of additional vacant places through other extraordinary admission processes for sportsmen, mature applicants
(over 23 years old), international students, foreign students from the Lusosphere, degree owners from other institutions, students from other institutions
(academic transfer), former students (readmission), and course change, which are subject to specific standards and regulations set by each institution or course
department. Most student costs are supported with public money. However, with the increasing tuition fees a student has to pay to attend a Portuguese state-run
higher education institution and the attraction of new types of students (many as part-time students or in evening classes) like employees, businessmen,
parents, and pensioners, many departments make a substantial profit from every additional student enrolled in courses, with benefits for the college or
university's gross tuition revenue and without loss of educational quality (teacher per student, computer per student, classroom size per student, etc.).
</item 13>

<item 14>
Greece
According to the Constitution, executive power is exercised by the President of the Republic and the Government. From the Constitutional amendment of 1986 the
President's duties were curtailed to a significant extent, and they are now largely ceremonial; most political power thus lies in the hands of the Prime
Minister. The position of Prime Minister, Greece's head of government, belongs to the current leader of the political party that can obtain a vote of confidence
by the Parliament. The President of the Republic formally appoints the Prime Minister and, on his recommendation, appoints and dismisses the other members of
the Cabinet.
</item 14>

<item 15>
European Central Bank
The European Central Bank had stepped up the buying of member nations debt. In response to the crisis of 2010, some proposals have surfaced for a collective
European bond issue that would allow the central bank to purchase a European version of US Treasury bills. To make European sovereign debt assets more similar
to a US Treasury, a collective guarantee of the member states' solvency would be necessary.[b] But the German government has resisted this proposal, and other
analyses indicate that "the sickness of the euro" is due to the linkage between sovereign debt and failing national banking systems. If the European central
bank were to deal directly with failing banking systems sovereign debt would not look as leveraged relative to national income in the financially weaker member
states.
</item 15>

<item 16>
Twelfth Amendment to the United States Constitution
The person having the greatest number of votes as Vice-President, shall be the Vice-President, if such number be a majority of the whole number of Electors
appointed, and if no person have a majority, then from the two highest numbers on the list, the Senate shall choose the Vice-President; a quorum for the purpose
shall consist of two - thirds of the whole number of Senators, and a majority of the whole number shall be necessary to a choice. But no person constitutionally
ineligible to the office of President shall be eligible to that of Vice-President of the United States.
</item 16>

<item 17>
European Union law
[citation needed] Since Ireland refused to consent to changes in the Treaty of Lisbon 2007, there remains one Commissioner for each of the 28 member states,
including the President and the High Representative for Foreign and Security Policy (currently Federica Mogherini). The Commissioners (and most importantly, the
portfolios they will hold) are bargained over intensively by the member states. The Commissioners, as a block, are then subject to a qualified majority vote of
the Council to approve, and majority approval of the Parliament. The proposal to make the Commissioners be drawn from the elected Parliament, was not adopted in
the Treaty of Lisbon. This means Commissioners are, through the appointment process, the unelected subordinates of member state governments.
</item 17>

<item 18>
Bernd Hüttemann
Bernd Hüttemann (born December 8, 1970 in Paderborn) is Vice President of the European Movement International and Secretary General of the European Movement
Germany.
</item 18>

<item 19>
Gold reserve
Top 20 according to World Gold Council's latest rankings (as at September 2017) Rank Country / Organization Gold holdings (in tonnes) Gold's share of forex
reserves United States 8,133.5 74.6% Germany 3,374.1 69.1% International Monetary Fund 2,814.0 N / A Italy 2,451.8 67.2% 5 France 2,435.9 65.0% 6 China 1,842.6
2.4% 7 Russia 1,729.4 16.8% 8 Switzerland 1,040.0 5.5% 9 Japan 765.2 2.5% 10 Netherlands 612.5 66.0% 11 India 557.8 5.8% 12 European Central Bank 504.8 24.0% 13
Turkey 482.9 18.3% 14 Taiwan 423.6 3.7% 15 Portugal 382.5 58.6% 16 Saudi Arabia 322.9 2.6% 17 United Kingdom 310.3 7.
</item 19>

<item 20>
Tanzania
United States President Barack Obama and key advisers introduced a series of regulatory proposals in June 2009. The proposals address consumer protection,
executive pay, bank financial cushions or capital requirements, expanded regulation of the shadow banking system and derivatives, and enhanced authority for the
Federal Reserve to safely wind-down systemically important institutions, among others. In January 2010, Obama proposed additional regulations limiting the
ability of banks to engage in proprietary trading. The proposals were dubbed "The Volcker Rule", in recognition of Paul Volcker, who has publicly argued for the
proposed changes.
</item 20>

<item 21>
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
</item 21>

<item 22>
European Union law
The remedy for a claimant where there has been a breach of the law is often monetary damages, but courts can also require specific performance or will grant an
injunction, in order to ensure the law is effective as possible.
</item 22>

<item 23>
Minister of State
Germany: Minister of State (Staatsminister in German) is the title given to a parliamentary state secretary (a member of parliament serving as a political aide
to a cabinet minister) serving in the Foreign Office or the Chancellor's Office. Accordingly, Minister of State ranks between a Secretary of State and a Federal
Minister. It is also used as the title of cabinet ministers of certain German states. Historically, the same title was used (sometimes alternating with other
styles), notably as head of government in certain of the many constituent monarchies of pre-reunion Germany, e.g. in Hesse - Darmstadt, Hesse - Kassel (or Hesse
- Cassel), Lippe, Schaumburg - Lippe, in Hannover, Mecklenburg - Strelitz, Reuss - Schleiz - Gera and Reuss Junior Line, electorate / kingdom Saxony, Saxe -
Altenburg, Saxe - Coburg - Gotha, Saxe - Meiningen, Saxe - Weimar - Eisenach, Schwarzburg - Rudolstadt and Schwarzburg - Sondershausen.
</item 23>

<item 24>
Vice President of the United States
The vice president is a statutory member of the National Security Council under the National Security Act of 1947, and through the 25th Amendment is the highest
- ranking official in the presidential line of succession in the executive branch of the federal government. The executive power of both the vice president and
the president is granted under Article Two, Section One of the Constitution. The vice president is indirectly elected, together with the president, to a four -
year term of office by the people of the United States through the Electoral College. The Office of the Vice President of the United States assists and
organizes the vice president's official functions.
</item 24>

<item 25>
President of the Senate
The Vice President of the United States is assigned the responsibility of presiding over the Senate and designated as its president by the United States
Constitution. The vice president, as President of the Senate, has the authority (ex officio, for he or she is not an elected member of the Senate) to cast a tie
- breaking vote. Other than this, the rules of the Senate grant its president very little power (in contrast to the powerful office of Speaker of the House of
Representatives).
</item 25>

<item 26>
Doris Pack
Doris Pack (born 18 March 1942, Schiffweiler) is a German politician, President of EPP Women ,President of the Robert Schuman Institute and former Member of the
European Parliament 1989-2014. She served as a member of the Bundestag 1974–1983 and 1985–1989. She is a member of the conservative Christian Democratic Union,
part of the European People's Party. Pack is the chair of the EU Committee on Culture and Education (since 2009).
</item 26>

<item 27>
Political party
More commonly, in cases where there are three or more parties, no one party is likely to gain power alone, and parties work with each other to form coalition
governments. This has been an emerging trend in the politics of the Republic of Ireland since the 1980s and is almost always the case in Germany on national and
state level, and in most constituencies at the communal level. Furthermore, since the forming of the Republic of Iceland there has never been a government not
led by a coalition (usually of the Independence Party and one other (often the Social Democratic Alliance). A similar situation exists in the Republic of
Ireland; since 1989, no one party has held power on its own. Since then, numerous coalition governments have been formed. These coalitions have been exclusively
led by one of either Fianna Fáil or Fine Gael. Political change is often easier with a coalition government than in one-party or two-party dominant
systems.[dubious – discuss] If factions in a two-party system are in fundamental disagreement on policy goals, or even principles, they can be slow to make
policy changes, which appears to be the case now in the U.S. with power split between Democrats and Republicans.
</item 27>

<item 28>
Scottish Parliament
The party, or parties, that hold the majority of seats in the Parliament forms the Scottish Government. In contrast to many other parliamentary systems,
Parliament elects a First Minister from a number of candidates at the beginning of each parliamentary term (after a general election). Any member can put their
name forward to be First Minister, and a vote is taken by all members of Parliament. Normally, the leader of the largest party is returned as First Minister,
and head of the Scottish Government. Theoretically, Parliament also elects the Scottish Ministers who form the government of Scotland and sit in the Scottish
cabinet, but such ministers are, in practice, appointed to their roles by the First Minister. Junior ministers, who do not attend cabinet, are also appointed to
assist Scottish ministers in their departments. Most ministers and their juniors are drawn from amongst the elected MSPs, with the exception of Scotland's Chief
Law Officers: the Lord Advocate and the Solicitor General. Whilst the First Minister chooses the ministers – and may decide to remove them at any time – the
formal appointment or dismissal is made by the Sovereign.
</item 28>

<item 29>
Poste Vaticane
Poste Vaticane is an organization responsible for postal service in Vatican City. The organization is part of the Post and Telegraphy Service.
</item 29>

<item 30>
Milan Cabrnoch
Milan Cabrnoch (born 6 August 1962 in Čáslav) is a Czech physician and politician. He was a Member of the European Parliament with the Civic Democratic Party,
part of the European Conservatives and Reformists and sat on the European Parliament's Committee on Employment and Social Affairs.
</item 30>

<item 31>
Karl Schiller
Karl August Fritz Schiller (24 April 1911 – 26 December 1994) was a German economist and politician of the Social Democratic Party (SPD). From 1966 to 1972, he
was Federal Minister of Economic Affairs and from 1971 to 1972 Federal Minister of Finance. He was the inventor of the "magic square", depicting Economic
equilibrium, and of the "Concerted activity" ("") to reflate the German market. He is thus seen as one of the most influential German economists beside Ludwig
Erhard.
</item 31>

<item 32>
Aaron Friedberg
Aaron Louis Friedberg (born April 16, 1956) served from 2003 to 2005 in the office of the Vice President of the United States as deputy assistant for
national-security affairs and director of policy planning.
</item 32>

<item 33>
European Union law
Although the European Union does not have a codified constitution, like every political body it has laws which "constitute" its basic governance structure. The
EU's primary constitutional sources are the Treaty on European Union (TEU) and the Treaty on the Functioning of the European Union (TFEU), which have been
agreed or adhered to among the governments of all 28 member states. The Treaties establish the EU's institutions, list their powers and responsibilities, and
explain the areas in which the EU can legislate with Directives or Regulations. The European Commission has the initiative to propose legislation. During the
ordinary legislative procedure, the Council (which are ministers from member state governments) and the European Parliament (elected by citizens) can make
amendments and must give their consent for laws to pass. The Commission oversees departments and various agencies that execute or enforce EU law. The "European
Council" (rather than the Council, made up of different government Ministers) is composed of the Prime Ministers or executive Presidents of the member states.
It appoints the Commissioners and the board of the European Central Bank.
</item 33>

<item 34>
Prime minister
This contrasts with the presidential system, in which the president (or equivalent) is both the head of state and the head of the government. In some
presidential or semi-presidential systems, such as those of France, Russia or South Korea, the prime minister is an official generally appointed by the
president but usually approved by the legislature and responsible for carrying out the directives of the president and managing the civil service. The head of
government of the People's Republic of China is referred to as the Premier of the State Council and the premier of the Republic of China (Taiwan) is also
appointed by the president, but requires no approval by the legislature.
</item 34>

<item 35>
History of economic thought
Milton Friedman (1912 -- 2006) of the Chicago School of Economics is one of the most influential economists of the late 20th, century, receiving the Nobel Prize
in Economics in 1976. He is known for A Monetary History of the United States (1963), in which he argued that the Great Depression was caused by the policies of
the Federal Reserve. Friedman argues that laissez - faire government policy is more desirable than government intervention in the economy. Governments should
aim for a neutral monetary policy oriented toward long - run economic growth, by gradual expansion of the money supply. He advocates the quantity theory of
money, that general prices are determined by money. Therefore, active monetary (e.g. easy credit) or fiscal (e.g. tax and spend) policy can have unintended
negative effects. In Capitalism and Freedom (1962), Friedman wrote:
</item 35>

<item 36>
Saint Helena
There are fifteen seats in the Legislative Council of Saint Helena, a unicameral legislature, in addition to a Speaker and a Deputy Speaker. Twelve of the
fifteen members are elected in elections held every four years. The three ex officio members are the Chief Secretary, Financial Secretary and Attorney General.
The Executive Council is presided over by the Governor, and consists of three ex officio officers and five elected members of the Legislative Council appointed
by the Governor. There is no elected Chief Minister, and the Governor acts as the head of government. In January 2013 it was proposed that the Executive Council
would be led by a "Chief Councillor" who would be elected by the members of the Legislative Council and would nominate the other members of the Executive
Council. These proposals were put to a referendum on 23 March 2013 where they were defeated by 158 votes to 42 on a 10% turnout.
</item 36>

<item 37>
Federal Reserve Board of Governors
The Board of Governors of the Federal Reserve System, commonly known as the Federal Reserve Board, is the main governing body of the Federal Reserve System. It
is charged with overseeing the Federal Reserve Banks and with helping implement monetary policy of the United States. Governors are appointed by the President
of the United States and confirmed by the Senate for staggered 14 - year terms.
</item 37>

<item 38>
Estonia
As a member of the European Union, Estonia is considered a high-income economy by the World Bank. The GDP (PPP) per capita of the country, a good indicator of
wealth, was in 2015 $28,781 according to the IMF, between that of Slovak Republic and Lithuania, but below that of other long-time EU members such as Italy or
Spain. The country is ranked 8th in the 2015 Index of Economic Freedom, and the 4th freest economy in Europe. Because of its rapid growth, Estonia has often
been described as a Baltic Tiger beside Lithuania and Latvia. Beginning 1 January 2011, Estonia adopted the euro and became the 17th eurozone member state.
</item 38>

<item 39>
Brian Moynihan
Brian Thomas Moynihan (born October 19, 1959) is an American lawyer, businessman and the chairman and CEO of Bank of America. He joined the board of directors,
following his promotion to president and CEO in 2010.
</item 39>

<item 40>
Vladimir Urutchev
Vladimir Urutchev () (born 1 October 1954 in Smolyan Province) is a Bulgarian politician who serves as a Member of the European Parliament (MEP) for the GERB.
Following Bulgaria's accession to the European Union in 2007, he was elected as one of the first group of Bulgarian members of the European Parliament. He was
subsequently re-elected in 2009. Before becoming an MEP, Urutchev had worked as a nuclear engineer at the Kozloduy Nuclear Power Plant.
</item 40>

<item 41>
European Central Bank
The primary objective of the European Central Bank, as mandated in Article 2 of the Statute of the ECB, is to maintain price stability within the Eurozone. The
basic tasks, as defined in Article 3 of the Statute, are to define and implement the monetary policy for the Eurozone, to conduct foreign exchange operations,
to take care of the foreign reserves of the European System of Central Banks and operation of the financial market infrastructure under the TARGET2 payments
system and the technical platform (currently being developed) for settlement of securities in Europe (TARGET2 Securities). The ECB has, under Article 16 of its
Statute, the exclusive right to authorise the issuance of euro banknotes. Member states can issue euro coins, but the amount must be authorised by the ECB
beforehand.
</item 41>

<item 42>
Party leaders of the United States Senate
The Constitution designates the Vice President of the United States as President of the United States Senate. The Constitution also calls for a President pro
tempore to serve as the leader of the body when the President of the Senate (the Vice President) is absent. In practice, neither the Vice President nor the
President pro tempore -- customarily the most senior (longest - serving) Senator in the majority party -- actually presides over the Senate on a daily basis;
that task is given to junior Senators of the majority party. Since the Vice President may be of a different party than the majority and is not a member subject
to discipline, the rules of procedure of the Senate give the presiding officer very little power and none beyond the presiding role. For these reasons, it is
the Majority Leader who, in practice, manages the Senate. This is in contrast to the House of Representatives where the elected Speaker of the House has a great
deal of discretionary power and generally presides over votes on bills.
</item 42>

<item 43>
Estonia
Estonia is a parliamentary representative democratic republic in which the Prime Minister of Estonia is the head of government and which includes a multi-party
system. The political culture is stable in Estonia, where power is held between two and three parties that have been in politics for a long time. This situation
is similar to other countries in Northern Europe. The former Prime Minister of Estonia, Andrus Ansip, is also Europe's longest-serving Prime Minister (from 2005
until 2014). The current Estonian Prime Minister is Taavi Rõivas, who is the former Minister of Social Affairs and the head of the Estonian Reform Party.
</item 43>

<item 44>
Scottish Parliament
Much of the work of the Scottish Parliament is done in committee. The role of committees is stronger in the Scottish Parliament than in other parliamentary
systems, partly as a means of strengthening the role of backbenchers in their scrutiny of the government and partly to compensate for the fact that there is no
revising chamber. The principal role of committees in the Scottish Parliament is to take evidence from witnesses, conduct inquiries and scrutinise legislation.
Committee meetings take place on Tuesday, Wednesday and Thursday morning when Parliament is sitting. Committees can also meet at other locations throughout
Scotland.
</item 44>

<item 45>
European Movement International
The European Movement International is a lobbying association that coordinates the efforts of associations and national councils with the goal of promoting
European integration, and disseminating information about it.
</item 45>

<item 46>
Reserve Bank of India
The Reserve Bank of India (RBI) is India's central banking institution, which controls the monetary policy of the Indian rupee. It commenced its operations on 1
April 1935 during the British Rule in accordance with the provisions of the Reserve Bank of India Act, 1934. The original share capital was divided into shares
of 100 each fully paid, which were initially owned entirely by private shareholders. Following India's independence on 15 August 1947, the RBI was nationalised
on 1 January 1949.
</item 46>

<item 47>
Callisto (moon)
Formerly proposed for a launch in 2020, the Europa Jupiter System Mission (EJSM) was a joint NASA/ESA proposal for exploration of Jupiter's moons. In February
2009 it was announced that ESA/NASA had given this mission priority ahead of the Titan Saturn System Mission. ESA's contribution still faced funding competition
from other ESA projects. EJSM consisted of the NASA-led Jupiter Europa Orbiter, the ESA-led Jupiter Ganymede Orbiter, and possibly a JAXA-led Jupiter
Magnetospheric Orbiter.
</item 47>

<item 48>
Bank of England
In 1998, it became an independent public organisation, wholly owned by the Treasury Solicitor on behalf of the government, with independence in setting monetary
policy.
</item 48>

<item 49>
Save Italy
Save Italy is the name of the economic recovery plan Italian Prime Minister Mario Monti. The package of fiscal adjustments is worth €30 billion ($40 billion)
over three years, and includes tax increases, pension cuts, stronger protection against tax evasion, and an increase in the retirement age. The reform package
is meant to reduce debt, balance the budget and increase investor confidence.
</item 49>

<item 50>
European Space Operations Centre
The European Space Operations Centre (ESOC) serves as the main mission control centre for the European Space Agency (ESA) and is located in Darmstadt, Germany.
ESOC's primary function is the operation of unmanned spacecraft on behalf of ESA and the launch and early orbit phases (LEOP) of ESA and third-party missions.
The Centre is also responsible for a range of operations-related activities within ESA and in cooperation with ESA's industry and international partners,
including ground systems engineering, software development, flight dynamics and navigation, development of mission control tools and techniques and space debris
studies.
</item 50>

<item 51>
Egidio Vagnozzi
Egidio Vagnozzi (26 February 1906 – 26 December 1980) was an Italian Cardinal of the Catholic Church. He served as the second president of the Prefecture for
the Economic Affairs of the Holy See from 1968 until his death, and was elevated to the cardinalate in 1967.
</item 51>

<item 52>
Germany
Germany has a network of 227 diplomatic missions abroad and maintains relations with more than 190 countries. As of 2011, Germany is the largest contributor to
the budget of the European Union (providing 20%) and the third largest contributor to the UN (providing 8%). Germany is a member of NATO, the OECD, the G8, the
G20, the World Bank and the IMF. It has played an influential role in the European Union since its inception and has maintained a strong alliance with France
and all neighbouring countries since 1990. Germany promotes the creation of a more unified European political, economic and security apparatus.The development
policy of Germany is an independent area of foreign policy. It is formulated by the Federal Ministry for Economic Cooperation and Development and carried out by
the implementing organisations. The German government sees development policy as a joint responsibility of the international community.
</item 52>

<item 53>
Economic Outlook
Economic Outlook is a quarterly academic journal published by Wiley-Blackwell on behalf of Oxford Economics. The journal was established in 1977. "Economic
Outlook" is a report detailing the forecast over the next five years for all United Kingdom macroeconomic indicators. The journal analyzes UK sectors such as
fiscal policy, the housing market, monetary policy, prices and wages, the labor market, economic activity and consumer demand, among other sectors. "Economic
Outlook" also features regular Feature Articles as well as a general economic assessment and overview of the United States, European and Japanese economies.
</item 53>

<item 54>
Chile
The Central Bank of Chile in Santiago serves as the central bank for the country. The Chilean currency is the Chilean peso (CLP). Chile is one of South
America's most stable and prosperous nations, leading Latin American nations in human development, competitiveness, income per capita, globalization, economic
freedom, and low perception of corruption. Since July 2013, Chile is considered by the World Bank as a ``high - income economy ''.
</item 54>

<item 55>
Estonia
The Prime Minister has the right to appoint a maximum of three such ministers, as the limit of ministers in one government is fifteen. It is also known as the
cabinet. The cabinet carries out the country's domestic and foreign policy, shaped by parliament; it directs and co-ordinates the work of government
institutions and bears full responsibility for everything occurring within the authority of executive power. The government, headed by the Prime Minister, thus
represents the political leadership of the country and makes decisions in the name of the whole executive power.
</item 55>

<item 56>
Federal Reserve
The U.S. Congress established three key objectives for monetary policy in the Federal Reserve Act: maximizing employment, stabilizing prices, and moderating
long - term interest rates. The first two objectives are sometimes referred to as the Federal Reserve's dual mandate. Its duties have expanded over the years,
and currently also include supervising and regulating banks, maintaining the stability of the financial system, and providing financial services to depository
institutions, the U.S. government, and foreign official institutions. The Fed conducts research into the economy and provides numerous publications, such as the
Beige Book and the FRED database.
</item 56>

<item 57>
Matilde Zimmermann
Matilde Zimmermann (born September 6, 1943) is an American author and professor who ran as the Socialist Workers Party candidate for United States Vice
President in 1980. The party had three different Presidential candidates that year, Andrew Pulley, Richard H. Congress and Clifton DeBerry depending on the
state. She was at the time a writer for the party newspaper "The Militant". Zimmermann also ran as an alternate vice presidential candidate for Andrea Gonzales
in some states in 1984; Melvin T. Mason was the presidential candidate.
</item 57>

<item 58>
European Central Bank
From late 2009 a handful of mainly southern eurozone member states started being unable to repay their national Euro-denominated government debt or to finance
the bail-out of troubled financial sectors under their national supervision without the assistance of third parties. This so-called European debt crisis began
after Greece's new elected government stopped masking its true indebtedness and budget deficit and openly communicated the imminent danger of a Greek sovereign
default. Seeing a sovereign default in the eurozone as a shock, the general public, international and European institutions, and the financial community started
to intensively reassess the economic situation and creditworthiness of eurozone states. Those eurozone states being assessed as not financially sustainable
enough on their current path, faced waves of credit rating downgrades and rising borrowing costs including increasing interest rate spreads. As a consequence,
the ability of these states to borrow new money to further finance their budget deficits or to refinance existing unsustainable debt levels was strongly
reduced.
</item 58>

<item 59>
Roselyne Bachelot
Roselyne Bachelot-Narquin, generally known as Roselyne Bachelot (born 24 December 1946 in Nevers, Nièvre), is a French politician, former Minister of Solidarity
and Social Cohesion, and a member of the Union for a Popular Movement, which is part of the European People's Party.
</item 59>

<item 60>
Scottish Parliament
Committees comprise a small number of MSPs, with membership reflecting the balance of parties across Parliament. There are different committees with their
functions set out in different ways. Mandatory Committees are committees which are set down under the Scottish Parliament's standing orders, which govern their
remits and proceedings. The current Mandatory Committees in the fourth Session of the Scottish Parliament are: Public Audit; Equal Opportunities; European and
External Relations; Finance; Public Petitions; Standards, Procedures and Public Appointments; and Delegated Powers and Law Reform.
</item 60>

<item 61>
Minister of Finance (India)
Minister of Finance Emblem of India Incumbent Arun Jaitley since 26 May 2014 Ministry of Finance Style The Honourable Member of Cabinet Cabinet Committee on
Security Appointer President on the advice of the Prime Minister Inaugural holder Liaquat Ali Khan Formation 29 October 1946
</item 61>

<item 62>
The Sun (United Kingdom)
The Sun has been openly antagonistic towards other European nations, particularly the French and Germans. During the 1980s and 1990s, the nationalities were
routinely described in copy and headlines as "frogs", "krauts" or "hun". As the paper is opposed to the EU it has referred to foreign leaders who it deemed
hostile to the UK in unflattering terms. Former President Jacques Chirac of France, for instance, was branded "le Worm". An unflattering picture of German
chancellor Angela Merkel, taken from the rear, bore the headline "I'm Big in the Bumdestag" (17 April 2006).
</item 62>

<item 63>
Enlargement of the European Union
The EU's predecessor, the European Economic Community, was founded with the Inner Six member states in 1958, when the Treaty of Rome came into force. Since
then, the EU's membership has grown to twenty - eight, with the latest member state being Croatia, which joined in July 2013. The most recent territorial
enlargement of the EU was the incorporation of Mayotte in 2014. The most notable territorial reductions of the EU, and its predecessors, were the exit of
Algeria upon independence in 1962 and the exit of Greenland in 1985.
</item 63>

<item 64>
Vincenzo Lavarra
Vincenzo Lavarra (born January 27, 1954) is an Italian politician and a Member of the European Parliament. He is a member of the Democrats of the Left (DS),
which is a part of the Socialist Group in the European Parliament. Lavarra is a member of the Committee on Industry, Research and Energy and the delegation for
relations with the countries of Southeast Asia and the Association of Southeast Asian Nations. He is a substitute on the Committee on Agriculture and Rural
Development and the delegation for relations with the People's Republic of China.
</item 64>

<item 65>
Augusto Graziani
Augusto Graziani (4 May 1933 – 5 January 2014) was an Italian economist, Professor in Political Economy at University la Sapienza, most known for his
contribution to monetary economics in founding monetary circuit theory.
</item 65>

<item 66>
Ron Ehrenreich
Ron Ehrenreich (born 1950) is an American credit union officer and teacher. He was the Vice-Presidential candidate for the Socialist Party USA in the 1988
United States presidential election, as the running mate of Willa Kenoyer. The ticket received 3,882 votes, 2,587 of the votes came from New Jersey. He has been
the treasurer of the Syracuse Cooperative Federal Credit Union since its opening in 1982. He later ran as a Green Party candidate for Onondaga County, New York
Comptroller in 1999. Ron is married to Sondra Roth, and has two children, Hanah and Sam.
</item 66>

<item 67>
European Union law
The European Commission is the main executive body of the European Union. Article 17(1) of the Treaty on European Union states the Commission should "promote
the general interest of the Union" while Article 17(3) adds that Commissioners should be "completely independent" and not "take instructions from any
Government". Under article 17(2), "Union legislative acts may only be adopted on the basis of a Commission proposal, except where the Treaties provide
otherwise." This means that the Commission has a monopoly on initiating the legislative procedure, although the Council is the "de facto catalyst of many
legislative initiatives". The Parliament can also formally request the Commission to submit a legislative proposal but the Commission can reject such a
suggestion, giving reasons. The Commission's President (currently an ex-Luxembourg Prime Minister, Jean-Claude Juncker) sets the agenda for the EU's work.
Decisions are taken by a simple majority vote, usually through a "written procedure" of circulating the proposals and adopting if there are no objections.
</item 67>

<item 68>
Tanzania
In a June 2008 speech, President and CEO of the New York Federal Reserve Bank Timothy Geithner—who in 2009 became Secretary of the United States Treasury—placed
significant blame for the freezing of credit markets on a "run" on the entities in the "parallel" banking system, also called the shadow banking system. These
entities became critical to the credit markets underpinning the financial system, but were not subject to the same regulatory controls. Further, these entities
were vulnerable because of maturity mismatch, meaning that they borrowed short-term in liquid markets to purchase long-term, illiquid and risky assets. This
meant that disruptions in credit markets would make them subject to rapid deleveraging, selling their long-term assets at depressed prices. He described the
significance of these entities:
</item 68>

<item 69>
Victoria (Australia)
The Premier of Victoria is the leader of the political party or coalition with the most seats in the Legislative Assembly. The Premier is the public face of
government and, with cabinet, sets the legislative and political agenda. Cabinet consists of representatives elected to either house of parliament. It is
responsible for managing areas of government that are not exclusively the Commonwealth's, by the Australian Constitution, such as education, health and law
enforcement. The current Premier of Victoria is Daniel Andrews.
</item 69>

<item 70>
Governor of the Bank of England
The 120th and current Governor is the Canadian Mark Carney, appointed in 2013. He is the first non-Briton to be appointed to the post, but made a commitment to
the Prime Minister to take up British citizenship.
</item 70>

<item 71>
European Central Bank
The European Central Bank (ECB; German: Europäische Zentralbank (EZB), French: Banque centrale européenne (BCE)) is the central bank for the euro and
administers monetary policy of the eurozone, which consists of 19 EU member states and is one of the largest currency areas in the world. It is one of the
world's most important central banks and is one of the seven institutions of the European Union (EU) listed in the Treaty on European Union (TEU). The capital
stock of the bank is owned by the central banks of all 28 EU member states. The Treaty of Amsterdam established the bank in 1998, and it is headquartered in
Frankfurt, Germany. As of 2015 the President of the ECB is Mario Draghi, former governor of the Bank of Italy, former member of the World Bank, and former
managing director of the Goldman Sachs international division (2002 -- 2005). The bank primarily occupied the Eurotower prior to, and during, the construction
of the new headquarters.
</item 71>

<item 72>
Cabinet of the United States
The heads of the executive departments and all other federal agency heads are nominated by the President and then presented to the Senate for confirmation or
rejection by a simple majority (although before the use of the ``nuclear option ''during the 113th US Congress, they could have been blocked by filibuster,
requiring cloture to be invoked by ​ ⁄ supermajority to further consideration). If approved, they receive their commission scroll, are sworn in and then begin
their duties.
</item 72>

<item 73>
Governor of Vatican City
The post of Governor of Vatican City (Governatore dello Stato della Città del Vaticano in Italian) was held by Marchese Camillo Serafini from the foundation of
the state in 1929 until his death in 1952. No successor was appointed, and the post itself was not mentioned in the Fundamental Law of Vatican City State issued
by Pope John Paul II on 26 November 2000, which entered into force on 22 February 2001.
</item 73>

<item 74>
Cyprus Popular Bank
She tendered her resignation due to disagreements, with the Governor of the Central Bank of Cyprus and the Central Bank Board members, who amended the lawyers
of the legacy entity, without consulting her. Veteran banker Chris Pavlou who is an expert in Treasury and risk management took over as Special Administrator of
the legacy entity in April 2015 until December 2016. The legacy entity is pursuing legal action against former major shareholder Marfin Investment Group.
</item 74>

<item 75>
European Central Bank
Although the ECB is governed by European law directly and thus not by corporate law applying to private law companies, its set-up resembles that of a
corporation in the sense that the ECB has shareholders and stock capital. Its capital is five billion euros which is held by the national central banks of the
member states as shareholders. The initial capital allocation key was determined in 1998 on the basis of the states' population and GDP, but the key is
adjustable. Shares in the ECB are not transferable and cannot be used as collateral.
</item 75>

<item 76>
Aurel Braun
Aurel Braun is Professor of International Relations and Political Science at the University of Toronto. He is also a senior member of the Centre for Eurasian,
Russian and East European Studies and of the Centre for International Studies, and a Fellow and Senator of Trinity College at the University of Toronto. Braun
has twice been appointed a Visiting Scholar at the Hoover Institution, Stanford University. Braun received his Ph.D. in international relations from the London
School of Economics (London, England). He is a Canadian citizen.
</item 76>

<item 77>
Ivo Visković
He was a member of the Civic Alliance of Serbia (1990-1996) and of Social Democratic Union from its foundation in 1996 until the beginning of his diplomatic
career in 2001, and has been member of the European Movement in Serbia and its Forum on International Relations (he was Forum's chairman from 2006 to 2008)
</item 77>

<item 78>
Sigmar Gabriel
Sigmar Hartmut Gabriel (born 12 September 1959) is a German politician who was Minister for Foreign Affairs from 2017 to 2018 and Vice-Chancellor of Germany
from 2013 to 2018. He was Leader of the Social Democratic Party of Germany (SPD) from 2009 to 2017, which made him the party's longest-serving leader since
Willy Brandt. He was the Federal Minister of the Environment from 2005 to 2009 and the Federal Minister for Economic Affairs and Energy from 2013 to 2017. From
1999 to 2003 Gabriel was Prime Minister of Lower Saxony.
</item 78>

<item 79>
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
</item 79>

<item 80>
President of the European Parliament
President of the European Parliament Logo of the Parliament Flag of the EU Incumbent Antonio Tajani since 17 January 2017 European Parliament Institutions of
the European Union Style Mr. President (When addressed in the Parliament) Status Presiding officer Member of European Parliament Residence Louise Weiss building
Seat Strasbourg, France Appointer European Parliament Term length Two years and six months, renewable once Inaugural holder Paul Henri Spaak / Robert Schuman
Formation 1952 / 1958 Deputy Vice President of the European Parliament Website europarl.europa.eu
</item 80>

<item 81>
Nicolas Merindol
Nicolas Mérindol (born 1961 in Cambrai in the Nord Department, France), was the former CEO of the Groupe Caisse d’Épargne. Since July 2012 he has been the
Chairman and Partner of Amilton, a financial services group. He was formerly the Vice-Chairman for France of Banca Leonardo, a position he took up in January
2010. He has also served as the Chairman of Constructa Asset Management’s Board of Directors since December 2012.
</item 81>

<item 82>
President of the International Olympic Committee
President of the International Olympic Committee Président du Comité international olympique Olympic rings Incumbent Thomas Bach since 10 September 2013
International Olympic Committee Style His Excellency Member of IOC Executive Board Residence Lausanne Palace Seat IOC Headquarters, Lausanne, Switzerland
Appointer IOC Session Elected by the IOC Members by secret ballot Term length Eight years Renewable once for four years Constituting instrument Olympic Charter
Formation 1894 First holder Demetrius Vikelas Website International Olympic Committee
</item 82>

<item 83>
European Union law
It appoints the Commissioners and the board of the European Central Bank. The European Court of Justice is the supreme judicial body which interprets EU law,
and develops it through precedent. The Court can review the legality of the EU institutions' actions, in compliance with the Treaties. It can also decide upon
claims for breach of EU laws from member states and citizens.
</item 83>

<item 84>
Philipp Rösler
Rösler joined the FDP and its political youth organization, the Young Liberals, in 1992. He was secretary of the FDP in the state of Lower Saxony from 2000 to
2004 and served as chairman of the FDP parliamentary group in the Lower Saxon state assembly from 2003. From 2001 to 2006, Rösler was a member in the regional
assembly of Hanover (district), where he was also deputy chairman of the parliamentary group. In May 2005, he was elected an observer of the federal FDP
executive committee. He received 95% of the votes, the best result of that party conference. At the state party conference in March 2006, Rösler was elected as
chairman of the Lower Saxon FDP with 96.4% of the votes; he succeeded Walter Hirche, who had decided to step down after twelve years at the helm. In April,
2008, Rösler was confirmed as the Lower Saxon FDP party chairman, receiving 95% of the votes.
</item 84>

<item 85>
Primus inter pares
Various modern figures such as the Chair of the Federal Reserve, the prime minister of parliamentary regimes, the Federal President of Switzerland, the Chief
Justice of the United States, the Archbishop of Canterbury of the Anglican Communion and the Ecumenical Patriarch of the Eastern Orthodox Church fall under both
senses: bearing higher status and various additional powers while remaining still merely equal to their peers in important senses.
</item 85>

<item 86>
European Rapid Operational Force
The European Rapid Operational Force (EUROFOR) was a multinational rapid reaction force composed of forces from four states of the European Union: Italy,
France, Portugal and Spain. It had a permanent staff capable of commanding operations, involving commitments of up to a Light Division in size. Eurofor was
formed in May 1995 in Lisbon, and was answerable to the Western European Union (WEU) directly. It was tasked with performing Petersberg tasks, including
humanitarian, peacekeeping and peace enforcement missions. With the merger of several WEU elements into the European Union, Eurofor had by and large become part
of the Common Security and Defence Policy. It was eventually transformed into an EU Battlegroup and was on standby from 1 July until 31 December 2011. On 2 July
2012, Eurofor was dissolved.
</item 86>

<item 87>
Antonia Parvanova
Antonyia Parvanova (; born 26 April 1962 in Dobrich) is a Bulgarian politician and Member of the European Parliament. She is a member of the National Movement
Simeon II, part of the Alliance of Liberals and Democrats for Europe, and became an MEP on 1 January 2007 with the accession of Bulgaria to the European Union.
</item 87>

<item 88>
Speaker of the New Zealand House of Representatives
In New Zealand, the Speaker of the House of Representatives (Māori: Te Mana Whakawā o te Whare) is the individual who chairs the country's legislative body, the
New Zealand House of Representatives. The individual who holds the position is elected by members of the House from among their number in the first session
after each general election. The current Speaker is Trevor Mallard, who was initially elected on 7 November 2017.
</item 88>

<item 89>
European Court of Auditors
It is frequently claimed that annual accounts have not been certified by the external auditor since 1994. In its annual report on the implementation of the 2009
EU Budget, the Court of Auditors found that the two biggest areas of the EU budget, agriculture and regional spending, have not been signed off on and remain
``materially affected by error ''.
</item 89>

<item 90>
Scottish Parliament
Reserved matters are subjects that are outside the legislative competence of the Scotland Parliament. The Scottish Parliament is unable to legislate on such
issues that are reserved to, and dealt with at, Westminster (and where Ministerial functions usually lie with UK Government ministers). These include abortion,
broadcasting policy, civil service, common markets for UK goods and services, constitution, electricity, coal, oil, gas, nuclear energy, defence and national
security, drug policy, employment, foreign policy and relations with Europe, most aspects of transport safety and regulation, National Lottery, protection of
borders, social security and stability of UK's fiscal, economic and monetary system.
</item 90>

<item 91>
Cork (city)
While local government in Ireland has limited powers in comparison with other countries, the council has responsibility for planning, roads, sanitation,
libraries, street lighting, parks, and a number of other important functions. Cork City Council has 31 elected members representing six electoral wards. The
members are affiliated to the following political parties: Fine Gael (5 members), Fianna Fáil (10 members), Sinn Féin (8 members), Anti-Austerity Alliance (3
members), Workers' Party (1 member), Independents (4 members). Certain councillors are co-opted to represent the city at the South-West Regional Authority. A
new Lord Mayor of Cork is chosen in a vote by the elected members of the council under a D'Hondt system count.
</item 91>

<item 92>
European Central Bank
However, if the debt rescheduling causes losses on loans held by European banks, it weakens the private banking system, which then puts pressure on the central
bank to come to the aid of those banks. Private-sector bond holders are an integral part of the public and private banking system. Another possible response is
for wealthy member countries to guarantee or purchase the debt of countries that have defaulted or are likely to default. This alternative requires that the tax
revenues and credit of the wealthy member countries be used to refinance the previous borrowing of the weaker member countries, and is politically
controversial.
</item 92>

<item 93>
2011 Latvian presidential election
Indirect presidential elections were held in Latvia on 2 June 2011. Incumbent president Valdis Zatlers was standing again, as well as Andris Bērziņš (Saeima
member for the Union of Greens and Farmers), a former head of SEB Unibanka (not to be confused with Andris Bērziņš, former PM from Latvia's First Party/Latvian
Way); Bērziņš was nominated by five Saeima members of the Union of Greens and Farmers just two days before the nomination deadline, although the party was
assumed to back Zatlers for reelection.
</item 93>

<item 94>
Franck Proust
Franck Proust (born 2 May 1963, in Poitiers) is a French politician of the Union for a Popular Movement and member of the European Parliament since 2011, first
vice-chair of the French EPP Group delegation in the European Parliament. He is first deputy mayor of Nîmes. Being originally an entrepreneur, he is also an
insurance agent in Nîmes.
</item 94>

<item 95>
Christophe Béchu
Christophe Béchu (born 11 June 1974 in Angers, Maine-et-Loire) is a French politician, President of the General Council of the Maine-et-Loire department since
2004 and Member of the European Parliament (MEP) elected in the 2009 European election to 2011 for the West France constituency. A former member of DL, he was a
member of the leading centre-right Union for a Popular Movement, later The Republicans, until leaving the party in early December 2017.
</item 95>

<item 96>
Speaker of the United States House of Representatives
The Speaker of the House is the presiding officer of the United States House of Representatives. The office was established in 1789 by Article I, Section 2 of
the United States Constitution. The Speaker is the political and parliamentary leader of the House of Representatives, and is simultaneously the House's
presiding officer, de facto leader of the body's majority party, and the institution's administrative head. Speakers also perform various other administrative
and procedural functions. Given these several roles and responsibilities, the Speaker usually does not personally preside over debates. That duty is instead
delegated to members of the House from the majority party. Neither does the Speaker regularly participate in floor debates nor vote.
</item 96>

<item 97>
Jean-Marie Cavada
Jean-Marie Cavada (born 24 February 1940 in Épinal, Vosges) is a French politician who served as a Member of the European Parliament for Ile de France from 2004
until 2019. Since 3 December 2011 he is president of the European Movement France.
</item 97>

<item 98>
Angela Merkel
Merkel was born in Hamburg in then-West Germany and moved to East Germany as an infant when her father, a Lutheran clergyman, received a pastorate in Perleberg.
She obtained a doctorate in quantum chemistry in 1986 and worked as a research scientist until 1989. Merkel entered politics in the wake of the Revolutions of
1989, and briefly served as a deputy spokesperson for the first democratically elected East German Government headed by Lothar de Maizière in 1990. Following
German reunification in 1990, Merkel was elected to the Bundestag for the state of Mecklenburg-Vorpommern, and has been reelected ever since. As the protégée of
Chancellor Helmut Kohl, Merkel was appointed as the Federal Minister for Women and Youth in Kohl's government in 1991, and became the Federal Minister for the
Environment, Nature Conservation and Nuclear Safety in 1994. After her party lost the federal election in 1998, Merkel was elected Secretary-General of the CDU
before becoming the party's first female leader two years later in the aftermath of a donations scandal that toppled Wolfgang Schäuble.
</item 98>

<item 99>
Estanislau da Silva
After Timor Leste achieved independence in 2002, Da Silva was appointed as the country's first Minister for Agriculture, Forestry and Fisheries. On 10 July
2006, he was sworn in as the First Deputy Prime Minister of Timor Leste. He was sworn in as the acting Prime Minister on 19 May 2007 to replace José Ramos-Horta
who had been elected President of the young nation. He left office when Xanana Gusmão was sworn in as Prime Minister on 8 August 2007, following the June 2007
parliamentary election.
</item 99>

<item 100>
Corina Crețu
Corina Crețu (born June 24, 1967 in Bucharest) is a Romanian politician and the incumbent European Commissioner for Regional Policy. Crețu is a member of the
Romanian PRO Romania and former Member of the European Parliament (sitting with the Progressive Alliance of Socialists and Democrats). Between June 2014 and
October 2014, she served as a Vice-President of the European Parliament.
</item 100>
=== END ITEM id=7f6ae278bd13805e ===
