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

=== ITEM id=1436c8805807592b ===
Gold sentences and facts:
Sentence 0: Office Term limits President Limited to being elected to a total of 2 four - year terms. A President by succession who completes more than two years of a former President's unfinished term may be elected in his or her own right only once, and 2 more four - year terms are permitted if they complete two years or less. Becoming a President by succession may happen to someone an unlimited number of times, for example, if he or she is Vice President and the President dies, resigns or is removed from office via impeachment conviction. Vice President Unlimited four - year terms House of Representatives Unlimited two - year terms Senate Unlimited six - year terms Supreme Court No term limits, appointed to serve ``during good behavior ''(but can be impeached and removed from office for`` high Crimes and Misdemeanors''); in practice a Justice serves until death or stepping down (by retirement or resignation)
  Fact 0.0: The President is limited to being elected to a total of 2 four-year terms.
  Fact 0.1: A President by succession who completes more than two years of a former President's unfinished term may be elected in his or her own right only once.
  Fact 0.2: A President by succession who completes two years or less of a former President's unfinished term may be elected to 2 more four-year terms.
  Fact 0.3: Becoming a President by succession may happen to someone an unlimited number of times.
  Fact 0.4: For example, a Vice President becomes President by succession if the President dies, resigns or is removed from office via impeachment conviction.
  Fact 0.5: The Vice President has unlimited four-year terms.
  Fact 0.6: The House of Representatives has unlimited two-year terms.
  Fact 0.7: The Senate has unlimited six-year terms.
  Fact 0.8: The Supreme Court has no term limits.
  Fact 0.9: Supreme Court justices are appointed to serve during good behavior.
  Fact 0.10: Supreme Court justices can be impeached and removed from office for high Crimes and Misdemeanors.
  Fact 0.11: In practice, a Supreme Court Justice serves until death or stepping down by retirement or resignation.
Sentence 1: In the UK, where devolved government is in place, the leaders of the Scottish, Northern Irish and Welsh Governments are styled First Minister. In India, The Prime Minister is referred to as "Pradhan Mantri", meaning "prime minister". In Pakistan, the prime minister is referred to as "Wazir-e-Azam", meaning "Grand Vizier".
  Fact 1.0: In the UK, where devolved government is in place, the leaders of the Scottish, Northern Irish and Welsh Governments are styled First Minister.
  Fact 1.1: In India, the Prime Minister is referred to as 'Pradhan Mantri', meaning 'prime minister'.
  Fact 1.2: In Pakistan, the prime minister is referred to as 'Wazir-e-Azam', meaning 'Grand Vizier'.
Sentence 2: First convened in 1973, the Senate's composition and powers are established by the Article 59 of the Constitution of Pakistan. Each province of Pakistan are represented by fourteen senators and eight senators from the tribal areas regardless of population, who serve staggered six-year terms. The Senate secretariat is located in the east wing of the Parliament Building; the National Assembly convenes in the west wing of the same building.
  Fact 2.0: The Senate of Pakistan was first convened in 1973.
  Fact 2.1: The composition and powers of the Senate of Pakistan are established by Article 59 of the Constitution of Pakistan.
  Fact 2.2: Each province of Pakistan is represented by fourteen senators.
  Fact 2.3: Eight senators represent the tribal areas of Pakistan regardless of population.
  Fact 2.4: Senators of Pakistan serve staggered six-year terms.
  Fact 2.5: The Senate secretariat is located in the east wing of the Parliament Building.
  Fact 2.6: The National Assembly convenes in the west wing of the same building.

Retrieved items:
<item 1>
Canada
The direct participation of the monarch and the governor general in areas of governance is limited. In practice, their use of the executive powers is directed
by the Cabinet, a committee of ministers of the Crown responsible to the elected House of Commons of Canada and chosen and headed by the prime minister (at
present Justin Trudeau), the head of government. The governor general or monarch may, though, in certain crisis situations exercise their power without
ministerial advice. To ensure the stability of government, the governor general will usually appoint as prime minister the individual who is the current leader
of the political party that can obtain the confidence of a plurality in the House of Commons. The Prime Minister's Office (PMO) is thus one of the most powerful
institutions in government, initiating most legislation for parliamentary approval and selecting for appointment by the Crown, besides the aforementioned, the
governor general, lieutenant governors, senators, federal court judges, and heads of Crown corporations and government agencies. The leader of the party with
the second-most seats usually becomes the leader of Her Majesty's Loyal Opposition and is part of an adversarial parliamentary system intended to keep the
government in check.
</item 1>

<item 2>
Term of office
In the United States, the president of the United States is elected indirectly through the United States Electoral College to a four - year term, with a term
limit of two terms (totaling eight years) or a maximum of ten years if the president acted as president for two years or less in a term where another was
elected as president, imposed by the Twenty - second Amendment to the United States Constitution, ratified in 1951.
</item 2>

<item 3>
Prime Minister of New Zealand
The Prime Minister of New Zealand (Māori: Te Pirimia o Aotearoa) is the head of government of New Zealand. The incumbent Prime Minister, Jacinda Ardern, leader
of the New Zealand Labour Party, took office on 26 October 2017.
</item 3>

<item 4>
Governor of Texas
The state's first constitution in 1845 established the office of governor, to serve for two years, but no more than four years out of every six (essentially a
limit of no more than two consecutive terms). The 1861 secessionist constitution set the term start date at the first Monday in the November following the
election. The 1866 constitution, adopted just after the American Civil War, increased terms to 4 years, but no more than 8 years out of every 12, and moved the
start date to the first Thursday after the organization of the legislature, or ``as soon thereafter as practicable ''. The Reconstruction constitution of 1869
removed the limit on terms, Texas remains one of 14 states with no gubernatorial term limit. The present constitution of 1876 shortened terms back to two years,
but a 1972 amendment increased it again to four years.
</item 4>

<item 5>
Primus inter pares
Primus inter pares (Ancient Greek: Πρῶτος μεταξὺ ἴσων, prōtos metaxỳ ísōn) is a Latin phrase meaning first among equals. It is typically used as an honorary
title for those who are formally equal to other members of their group but are accorded unofficial respect, traditionally owing to their seniority in office.
Historically, the princeps senatus of the Roman Senate was such a figure and initially bore only the distinction that he was allowed to speak first during
debate. Also, Constantine the Great was given the role of primus inter pares. However, the term is also often used ironically or self - deprecatingly by leaders
with much higher status as a form of respect, camaraderie, or propaganda. After the fall of the Republic, Roman emperors initially referred to themselves only
as princeps despite having power of life and death over their ``fellow citizens ''.
</item 5>

<item 6>
Scottish Parliament
Several procedures enable the Scottish Parliament to scrutinise the Government. The First Minister or members of the cabinet can deliver statements to
Parliament upon which MSPs are invited to question. For example, at the beginning of each parliamentary year, the First Minister delivers a statement to the
chamber setting out the Government's legislative programme for the forthcoming year. After the statement has been delivered, the leaders of the opposition
parties and other MSPs question the First Minister on issues related to the substance of the statement.
</item 6>

<item 7>
Estanislau da Silva
After Timor Leste achieved independence in 2002, Da Silva was appointed as the country's first Minister for Agriculture, Forestry and Fisheries. On 10 July
2006, he was sworn in as the First Deputy Prime Minister of Timor Leste. He was sworn in as the acting Prime Minister on 19 May 2007 to replace José Ramos-Horta
who had been elected President of the young nation. He left office when Xanana Gusmão was sworn in as Prime Minister on 8 August 2007, following the June 2007
parliamentary election.
</item 7>

<item 8>
Speaker of the New Zealand House of Representatives
In New Zealand, the Speaker of the House of Representatives (Māori: Te Mana Whakawā o te Whare) is the individual who chairs the country's legislative body, the
New Zealand House of Representatives. The individual who holds the position is elected by members of the House from among their number in the first session
after each general election. The current Speaker is Trevor Mallard, who was initially elected on 7 November 2017.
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
Hung parliament
Since the elections of 1929, there have been three general elections that resulted in hung parliaments in the UK.  The first was the election in February 1974,
and the ensuing parliament lasted only until October. The second was the May 2010 election, the result of which was a hung parliament with the Conservative
party as the largest single party. The results for the 3 main parties were: Conservatives 306, Labour 258, Liberal Democrats 57. The third one resulted from the
snap election held in June 2017 that had been called for by Theresa May in order to strengthen her majority heading into Brexit negotiations later in 2017.
However, this election backfired on May and her Conservative Party, resulting in a hung parliament after the snap election.The formation of the coalition
resulting from the 2010 election led to the Fixed-term Parliaments Act 2011, which instituted fixed five-year Parliaments and transferred the power to call
early elections from the Prime Minister to Parliament itself.
</item 10>

<item 11>
Erna Solberg
Erna Solberg (; born 24 February 1961) is a Norwegian politician serving as Prime Minister of Norway since 2013 and Leader of the Conservative Party since May
2004.
</item 11>

<item 12>
Prime minister
This contrasts with the presidential system, in which the president (or equivalent) is both the head of state and the head of the government. In some
presidential or semi-presidential systems, such as those of France, Russia or South Korea, the prime minister is an official generally appointed by the
president but usually approved by the legislature and responsible for carrying out the directives of the president and managing the civil service. The head of
government of the People's Republic of China is referred to as the Premier of the State Council and the premier of the Republic of China (Taiwan) is also
appointed by the president, but requires no approval by the legislature.
</item 12>

<item 13>
Prime minister
Bahrain's prime minister, Sheikh Khalifah bin Sulman Al Khalifah has been in the post since 1970, making him the longest serving non-elected prime minister.
</item 13>

<item 14>
President of Mexico
The presidential term was set at four years from 1821 to 1934, and has been set at six years since 1934. The president is elected by direct, popular, universal
suffrage. Whoever wins a simple plurality of the national vote is elected; there is no runoff election.
</item 14>

<item 15>
Victoria (Australia)
The Premier of Victoria is the leader of the political party or coalition with the most seats in the Legislative Assembly. The Premier is the public face of
government and, with cabinet, sets the legislative and political agenda. Cabinet consists of representatives elected to either house of parliament. It is
responsible for managing areas of government that are not exclusively the Commonwealth's, by the Australian Constitution, such as education, health and law
enforcement. The current Premier of Victoria is Daniel Andrews.
</item 15>

<item 16>
Prime Minister of Pakistan
Prime Minister of the Islamic Republic of Pakistan وزیر اعظم Standard of the Prime Minister of Pakistan Incumbent Nasirul Mulk (caretaker) since 1 June 2018
Style His Excellency (diplomatic) Mr. Prime Minister (informal) Honourable Prime Minister (formal) Member of Cabinet Common Interests Council National Assembly
Reports to President Residence Prime Minister House Seat Islamabad Appointer ECP: by a Convention that is held in the National Assembly, based on appointee's
ability to command confidence among the majority of the members. Term length 5 years. Inaugural holder Liaquat Ali Khan (1947 -- 1951) Formation 14 August 1947;
70 years ago (1947 - 08 - 14) Website www.pmo.gov.pk/
</item 16>

<item 17>
Political party
The UK political system, while technically a multi-party system, has functioned generally as a two-party (sometimes called a "two-and-a-half party") system;
since the 1920s the two largest political parties have been the Conservative Party and the Labour Party. Before the Labour Party rose in British politics the
Liberal Party was the other major political party along with the Conservatives. Though coalition and minority governments have been an occasional feature of
parliamentary politics, the first-past-the-post electoral system used for general elections tends to maintain the dominance of these two parties, though each
has in the past century relied upon a third party to deliver a working majority in Parliament. (A plurality voting system usually leads to a two-party system, a
relationship described by Maurice Duverger and known as Duverger's Law.) There are also numerous other parties that hold or have held a number of seats in
Parliament.
</item 17>

<item 18>
Estonia
Estonia is a parliamentary representative democratic republic in which the Prime Minister of Estonia is the head of government and which includes a multi-party
system. The political culture is stable in Estonia, where power is held between two and three parties that have been in politics for a long time. This situation
is similar to other countries in Northern Europe. The former Prime Minister of Estonia, Andrus Ansip, is also Europe's longest-serving Prime Minister (from 2005
until 2014). The current Estonian Prime Minister is Taavi Rõivas, who is the former Minister of Social Affairs and the head of the Estonian Reform Party.
</item 18>

<item 19>
Term limits in the United States
Office Term limits President Limited to being elected to a total of 2 four - year terms. A President by succession who completes more than two years of a former
President's unfinished term may be elected in his or her own right only once, and 2 more four - year terms are permitted if they complete two years or less.
Becoming a President by succession may happen to someone an unlimited number of times, for example, if he or she is Vice President and the President dies,
resigns or is removed from office via impeachment conviction. Vice President Unlimited four - year terms House of Representatives Unlimited two - year terms
Senate Unlimited six - year terms Supreme Court No term limits, appointed to serve ``during good behavior ''(but can be impeached and removed from office for``
high Crimes and Misdemeanors''); in practice a Justice serves until death or stepping down (by retirement or resignation)
</item 19>

<item 20>
Israel
Israel operates under a parliamentary system as a democratic republic with universal suffrage. A member of parliament supported by a parliamentary majority
becomes the prime minister—usually this is the chair of the largest party. The prime minister is the head of government and head of the cabinet. Israel is
governed by a 120-member parliament, known as the Knesset. Membership of the Knesset is based on proportional representation of political parties, with a 3.25%
electoral threshold, which in practice has resulted in coalition governments.
</item 20>

<item 21>
Elections in the United States
The United States has a presidential system of government, which means that the executive and legislature are elected separately. Article One of the United
States Constitution requires that any election for the U.S. President must occur on a single day throughout the country; elections for Congressional offices,
however, can be held at different times. Congressional and presidential elections take place simultaneously every four years, and the intervening Congressional
elections, which take place every two years, are called Midterm elections.
</item 21>

<item 22>
Parliament
In the United Kingdom, Parliament consists of the House of Commons, the House of Lords, and the Monarch. The House of Commons is composed of 650 (soon to be
600) members who are directly elected by British citizens to represent single - member constituencies. The leader of a Party that wins more than half the seats,
or less than half but is able to gain the support of smaller parties to achieve a majority in the house is invited by the Monarch to form a government. The
House of Lords is a body of long - serving, unelected members: Lords Temporal - 92 of whom inherit their titles (and of whom 90 are elected internally by
members of the House to lifetime seats), 588 of whom have been appointed to lifetime seats, and Lords Spiritual - 26 bishops, who are part of the house while
they remain in office.
</item 22>

<item 23>
Union territory
The Parliament of India can pass a law to amend the Constitution and provide a Legislature with elected Members and a Chief Minister for a Union Territory, as
it has done for Delhi and Puducherry. In general, The President of India appoints an administrator or lieutenant - governor for each UT. There are seven union
territories, including Chandigarh, the joint capital of Punjab and Haryana.
</item 23>

<item 24>
Primus inter pares
Various modern figures such as the Chair of the Federal Reserve, the prime minister of parliamentary regimes, the Federal President of Switzerland, the Chief
Justice of the United States, the Archbishop of Canterbury of the Anglican Communion and the Ecumenical Patriarch of the Eastern Orthodox Church fall under both
senses: bearing higher status and various additional powers while remaining still merely equal to their peers in important senses.
</item 24>

<item 25>
Samoa
Fiame Mata'afa Faumuina Mulinu’u II, one of the four highest-ranking paramount chiefs in the country, became Samoa's first Prime Minister. Two other paramount
chiefs at the time of independence were appointed joint heads of state for life. Tupua Tamasese Mea'ole died in 1963, leaving Malietoa Tanumafili II sole head
of state until his death on 11 May 2007, upon which Samoa changed from a constitutional monarchy to a parliamentary republic de facto. The next Head of State,
Tuiatua Tupua Tamasese Efi, was elected by the legislature on 17 June 2007 for a fixed five-year term, and was re-elected unopposed in July 2012.
</item 25>

<item 26>
Prime minister
In the UK, where devolved government is in place, the leaders of the Scottish, Northern Irish and Welsh Governments are styled First Minister. In India, The
Prime Minister is referred to as "Pradhan Mantri", meaning "prime minister". In Pakistan, the prime minister is referred to as "Wazir-e-Azam", meaning "Grand
Vizier".
</item 26>

<item 27>
President of the European Parliament
President of the European Parliament Logo of the Parliament Flag of the EU Incumbent Antonio Tajani since 17 January 2017 European Parliament Institutions of
the European Union Style Mr. President (When addressed in the Parliament) Status Presiding officer Member of European Parliament Residence Louise Weiss building
Seat Strasbourg, France Appointer European Parliament Term length Two years and six months, renewable once Inaugural holder Paul Henri Spaak / Robert Schuman
Formation 1952 / 1958 Deputy Vice President of the European Parliament Website europarl.europa.eu
</item 27>

<item 28>
Manmohan Singh
Manmohan Singh (; born 26 September 1932) is an Indian economist and politician who served as the Prime Minister of India from 2004 to 2014. The first Sikh in
office, Singh was also the first prime minister since Jawaharlal Nehru to be re-elected after completing a full five-year term.
</item 28>

<item 29>
Australia
Each state and major mainland territory has its own parliament — unicameral in the Northern Territory, the ACT and Queensland, and bicameral in the other
states. The states are sovereign entities, although subject to certain powers of the Commonwealth as defined by the Constitution. The lower houses are known as
the Legislative Assembly (the House of Assembly in South Australia and Tasmania); the upper houses are known as the Legislative Council. The head of the
government in each state is the Premier and in each territory the Chief Minister. The Queen is represented in each state by a governor; and in the Northern
Territory, the Administrator. In the Commonwealth, the Queen's representative is the Governor-General.The Commonwealth Parliament also directly administers the
following external territories: Ashmore and Cartier Islands; Australian Antarctic Territory; Christmas Island; Cocos (Keeling) Islands; Coral Sea Islands; Heard
Island and McDonald Islands; and Jervis Bay Territory, a naval base and sea port for the national capital in land that was formerly part of New South Wales. The
external territory of Norfolk Island previously exercised considerable autonomy under the Norfolk Island Act 1979 through its own legislative assembly and an
Administrator to represent the Queen.
</item 29>

<item 30>
States of Germany
The Basic Law of the Federal Republic of Germany, the federal constitution, stipulates that the structure of each Federal State's government must "conform to
the principles of republican, democratic, and social government, based on the rule of law" (Article 28). Most of the states are governed by a cabinet led by a
Ministerpräsident (Minister-President), together with a unicameral legislative body known as the Landtag (State Diet). The states are parliamentary republics
and the relationship between their legislative and executive branches mirrors that of the federal system: the legislatures are popularly elected for four or
five years (depending on the state), and the Minister-President is then chosen by a majority vote among the Landtag's members. The Minister-President appoints a
cabinet to run the state's agencies and to carry out the executive duties of the state's government.
</item 30>

<item 31>
Hung parliament
This was the idea of the Deputy Prime Minister Nick Clegg, then the leader of the Liberal Democrats, who said that this would stop the Prime Minister and leader
of the Conservative Party, David Cameron, from calling a snap election to end the hung parliament, as many other Conservatives had requested.
</item 31>

<item 32>
Scottish Parliament
The party, or parties, that hold the majority of seats in the Parliament forms the Scottish Government. In contrast to many other parliamentary systems,
Parliament elects a First Minister from a number of candidates at the beginning of each parliamentary term (after a general election). Any member can put their
name forward to be First Minister, and a vote is taken by all members of Parliament. Normally, the leader of the largest party is returned as First Minister,
and head of the Scottish Government. Theoretically, Parliament also elects the Scottish Ministers who form the government of Scotland and sit in the Scottish
cabinet, but such ministers are, in practice, appointed to their roles by the First Minister. Junior ministers, who do not attend cabinet, are also appointed to
assist Scottish ministers in their departments. Most ministers and their juniors are drawn from amongst the elected MSPs, with the exception of Scotland's Chief
Law Officers: the Lord Advocate and the Solicitor General. Whilst the First Minister chooses the ministers – and may decide to remove them at any time – the
formal appointment or dismissal is made by the Sovereign.
</item 32>

<item 33>
Two-party system
In contrast, in the United Kingdom and Australia and in other parliamentary systems and elsewhere, the term two - party system is sometimes used to indicate an
arrangement in which two major parties dominate elections but in which there are viable third parties which do win seats in the legislature, and in which the
two major parties exert proportionately greater influence than their percentage of votes would suggest.
</item 33>

<item 34>
Iran
The President is responsible for the implementation of the Constitution and for the exercise of executive powers, except for matters directly related to the
Supreme Leader, who has the final say in all matters. The President appoints and supervises the Council of Ministers, coordinates government decisions, and
selects government policies to be placed before the legislature. Eight Vice-Presidents serve under the President, as well as a cabinet of twenty-two ministers,
who must all be approved by the legislature.
</item 34>

<item 35>
Saint Helena
There are fifteen seats in the Legislative Council of Saint Helena, a unicameral legislature, in addition to a Speaker and a Deputy Speaker. Twelve of the
fifteen members are elected in elections held every four years. The three ex officio members are the Chief Secretary, Financial Secretary and Attorney General.
The Executive Council is presided over by the Governor, and consists of three ex officio officers and five elected members of the Legislative Council appointed
by the Governor. There is no elected Chief Minister, and the Governor acts as the head of government. In January 2013 it was proposed that the Executive Council
would be led by a "Chief Councillor" who would be elected by the members of the Legislative Council and would nominate the other members of the Executive
Council. These proposals were put to a referendum on 23 March 2013 where they were defeated by 158 votes to 42 on a 10% turnout.
</item 35>

<item 36>
Indian National Congress
From 2004 to 2014, the Congress - led United Progressive Alliance, a coalition of several regional parties, formed the Indian government, and was headed by
Prime Minister Manmohan Singh. The leader of the party during the period, Sonia Gandhi has served the longest term as the president of the party. As of March
2018, the party is in power in three states: Punjab, Karnataka and Mizoram and the union territory of Puducherry.
</item 36>

<item 37>
Political party
with power split between Democrats and Republicans. Still coalition governments struggle, sometimes for years, to change policy and often fail altogether, post
World War II France and Italy being prime examples. When one party in a two-party system controls all elective branches, however, policy changes can be both
swift and significant. Democrats Woodrow Wilson, Franklin Roosevelt and Lyndon Johnson were beneficiaries of such fortuitous circumstances, as were Republicans
as far removed in time as Abraham Lincoln and Ronald Reagan. Barack Obama briefly had such an advantage between 2009 and 2011.
</item 37>

<item 38>
Egypt
On 18 January 2014, the interim government successfully institutionalised a more secular constitution. The president is elected to a four-year term and may
serve 2 terms. The parliament may impeach the president. Under the constitution, there is a guarantee of gender equality and absolute freedom of thought. The
military retains the ability to appoint the national Minister of Defence for the next 8 years. Under the constitution, political parties may not be based on
"religion, race, gender or geography".
</item 38>

<item 39>
President's rule
The article was used for the first time in Uttar Pradesh 1954. It was also used in the state of Patiala and East Punjab States Union (PEPSU) and during the
Vimochana Samaram to dismiss the democratically elected Communist state government of Kerala on 31 July 1959. In the 1970s and 1980s, it was common for the
central government to dismiss state governments led by opposition parties. The Indira Gandhi regime and post-emergency Janata Party were noted for this
practice. Indira Gandhi's government between 1966 and 1977 is known to have imposed President's rule 39 times in different states. Similarly, the Janata Party
which came to power after the emergency issued President's rule in 9 states which were ruled by Congress.
</item 39>

<item 40>
Prime Minister of Pakistan
This position places its holder in leadership of the nation and in control over all matters of internal and foreign policy. The last holder of this position was
Nawaz Sharif who was recently disqualified by the Supreme Court. He was replaced by interim Prime Minister Shahid Khaqan Abbasi. The Prime Minister is elected
by the members of the National Assembly and therefore is usually the leader of the majority party in the parliament. The Constitution of Pakistan vests the
executive powers in the Prime Minister, who is responsible for appointing the Cabinet as well as running the executive branch, taking and authorising executive
decisions, appointments and recommendations that require executive confirmation of the Prime Minister.
</item 40>

<item 41>
List of chief ministers of Delhi
The Chief Minister of Delhi is the chief executive of the National Capital Territory of Delhi in north India. According to the Constitution of India, the
lieutenant governor is Delhi's de jure head, but de facto executive authority rests with its chief minister. Following elections to the Delhi Legislative
Assembly, the lieutenant governor usually invites the party with a majority of seats to form the government. The President of India, on the advice of the
lieutenant governor, appoints the chief minister, whose council of ministers are collectively responsible to the assembly. Given that he has the confidence of
the assembly, the chief minister's term is for five years and is subject to no term limits.
</item 41>

<item 42>
House of Commons of Canada
House of Commons of Canada Chambre des communes du Canada 42nd Parliament Type Type Lower House of the Parliament of Canada Leadership Speaker Geoff Regan,
Liberal Since December 3, 2015 Prime Minister Justin Trudeau, Liberal Since November 4, 2015 Leader of the Official Opposition Andrew Scheer, Conservative Since
May 27, 2017 Leader of the Government in the House of Commons Bardish Chagger, Liberal Since August 19, 2016 Opposition House Leader Candice Bergen,
Conservative Since September 15, 2016 Structure Seats 338 Political groups HM Government Liberal Party (183) HM Loyal Opposition Conservative Party (97) Other
Parties New Democratic Party (44) Bloc Québécois (10) Green Party (1) Independent (2) Vacant (1) Salary C $172,700 (sessional indemnity effective April 1, 2017)
Elections Voting system First - past - the - post Last election October 19, 2015 Next election Scheduled for October 21, 2019 Meeting place Centre Block --
Parliament Hill Ottawa Website www.ourcommons.ca
</item 42>

<item 43>
Congress of Deputies
The deputies' term of office finishes four years after their election or when the Cortes are dissolved, which can take place jointly or separately with the
dissolution of the Senate. The dissolution's right belongs to the Monarch who exercises it by request of the President of the Government after the deliberation
of the Council of Ministers and under its sole responsibility. The dissolution of the Cortes also takes place if there is a failed legislature or two months
after a failed investiture session, in this case the Sovereign dissolves the house with the countersign of the President of the Congress of Deputies. During
their mandate, the deputies have some guarantees and privileges in order to carry their responsibilities out according to Section 97 of the Spanish
Constitution.
</item 43>

<item 44>
Estonia
The Prime Minister has the right to appoint a maximum of three such ministers, as the limit of ministers in one government is fifteen. It is also known as the
cabinet. The cabinet carries out the country's domestic and foreign policy, shaped by parliament; it directs and co-ordinates the work of government
institutions and bears full responsibility for everything occurring within the authority of executive power. The government, headed by the Prime Minister, thus
represents the political leadership of the country and makes decisions in the name of the whole executive power.
</item 44>

<item 45>
Minister of State
Germany: Minister of State (Staatsminister in German) is the title given to a parliamentary state secretary (a member of parliament serving as a political aide
to a cabinet minister) serving in the Foreign Office or the Chancellor's Office. Accordingly, Minister of State ranks between a Secretary of State and a Federal
Minister. It is also used as the title of cabinet ministers of certain German states. Historically, the same title was used (sometimes alternating with other
styles), notably as head of government in certain of the many constituent monarchies of pre-reunion Germany, e.g. in Hesse - Darmstadt, Hesse - Kassel (or Hesse
- Cassel), Lippe, Schaumburg - Lippe, in Hannover, Mecklenburg - Strelitz, Reuss - Schleiz - Gera and Reuss Junior Line, electorate / kingdom Saxony, Saxe -
Altenburg, Saxe - Coburg - Gotha, Saxe - Meiningen, Saxe - Weimar - Eisenach, Schwarzburg - Rudolstadt and Schwarzburg - Sondershausen.
</item 45>

<item 46>
Prime Minister of Jamaica
The Prime Minister of Jamaica is Jamaica's head of government, currently Andrew Holness. Holness, as leader of the governing Jamaica Labour Party (JLP), was
sworn in as Prime Minister on 3 March 2016, succeeding People's National Party (PNP) leader Portia Simpson - Miller. This was a result of the JLP's victory in
Jamaica's 25 February 2016 general election.
</item 46>

<item 47>
Greece
According to the Constitution, executive power is exercised by the President of the Republic and the Government. From the Constitutional amendment of 1986 the
President's duties were curtailed to a significant extent, and they are now largely ceremonial; most political power thus lies in the hands of the Prime
Minister. The position of Prime Minister, Greece's head of government, belongs to the current leader of the political party that can obtain a vote of confidence
by the Parliament. The President of the Republic formally appoints the Prime Minister and, on his recommendation, appoints and dismisses the other members of
the Cabinet.
</item 47>

<item 48>
Marshall Islands
Legislative power lies with the Nitijela. The upper house of Parliament, called the Council of Iroij, is an advisory body comprising twelve tribal chiefs. The
executive branch consists of the President and the Presidential Cabinet, which consists of ten ministers appointed by the President with the approval of the
Nitijela. The twenty-four electoral districts into which the country is divided correspond to the inhabited islands and atolls. There are currently four
political parties in the Marshall Islands: Aelon̄ Kein Ad (AKA), United People's Party (UPP), Kien Eo Am (KEA) and United Democratic Party (UDP). Rule is shared
by the AKA and the UDP. The following senators are in the legislative body:
</item 48>

<item 49>
Two-party system
A two - party system is a party system where two major political parties dominate the government. One of the two parties typically holds a majority in the
legislature and is usually referred to as the majority or governing party while the other is the minority or opposition party. Around the world, the term has
different senses. For example, in the United States, Jamaica, and Malta, the sense of two party system describes an arrangement in which all or nearly all
elected officials belong to one of the only two major parties, and third parties rarely win any seats in the legislature. In such arrangements, two - party
systems are thought to result from various factors like winner takes all election rules. In such systems, while chances for third party candidates winning
election to major national office are remote, it is possible for groups within the larger parties, or in opposition to one or both of them, to exert influence
on the two major parties.
</item 49>

<item 50>
2017 United Kingdom general election
The United Kingdom general election of 2017 took place on Thursday 8 June. Each of the 650 constituencies elected one Member of Parliament (MP) to the House of
Commons. Under the Fixed - term Parliaments Act 2011 an election had not been due until 7 May 2020, but a call by Prime Minister Theresa May for a snap election
was ratified by the necessary supermajority in a 522 - 13 vote in the House of Commons on 19 April 2017.
</item 50>
=== END ITEM id=1436c8805807592b ===

=== ITEM id=5c9ebe8ad7b6c80f ===
Gold sentences and facts:
Sentence 0: The 2012 US Open Men's Singles final was the championship tennis match of the Men's Singles tournament at the 2012 US Open. In the final, Andy Murray defeated defending champion Novak Djokovic 7 -- 6, 7 -- 5, 2 -- 6, 3 -- 6, 6 -- 2 to win the match. It was the equal - longest US Open men's final in history, lasting 4 hours and 54 minutes (equalling the 1988 US Open final played by Ivan Lendl and Mats Wilander), and the equal second - longest men's final in the Open era, only behind the 2012 Australian Open final. By winning the 2012 US Open, Murray became the first British man since Fred Perry in 1936 to win a Grand Slam singles title, and the first British man in the Open Era to do so. The match is a significant part of the rivalry between the two players. This match also marked a milestone for Murray, as it was his 100th match win at a grand slam tournament.
  Fact 0.0: The 2012 US Open Men's Singles final was the championship tennis match of the Men's Singles tournament at the 2012 US Open.
  Fact 0.1: In the final, Andy Murray defeated defending champion Novak Djokovic 7–6, 7–5, 2–6, 3–6, 6–2 to win the match.
  Fact 0.2: The final was the equal-longest US Open men's final in history, lasting 4 hours and 54 minutes.
  Fact 0.3: The final equalled the 1988 US Open final played by Ivan Lendl and Mats Wilander in length.
  Fact 0.4: The final was the equal second-longest men's final in the Open era, behind only the 2012 Australian Open final.
  Fact 0.5: By winning the 2012 US Open, Murray became the first British man since Fred Perry in 1936 to win a Grand Slam singles title.
  Fact 0.6: Murray was the first British man in the Open Era to win a Grand Slam singles title.
  Fact 0.7: The match is a significant part of the rivalry between the two players.
  Fact 0.8: The match was Murray's 100th match win at a grand slam tournament.
Sentence 1: Andy Murray and Jamie Murray were the defending champions but decided to participate at Basel instead. The brothers Bob and Mike Bryan became the new champions, defeating Eric Butorac and Jean-Julien Rojer in the final.
  Fact 1.0: Andy Murray and Jamie Murray were the defending champions in men's doubles but decided to participate at Basel instead.
  Fact 1.1: Bob and Mike Bryan became the new champions.
  Fact 1.2: Bob and Mike Bryan defeated Eric Butorac and Jean-Julien Rojer in the final.

Retrieved items:
<item 1>
List of Grand Slam women's doubles champions
Althea Gibson, Renée Schuurman, Helen Gourlay Cawley, Anne Smith, Kathy Jordan, Cara Black, / Liezel Huber, Sara Errani, Roberta Vinci, Bethanie Mattek - Sands,
Lucie Šafářová
</item 1>

<item 2>
2011 Family Circle Cup – Doubles
Mirza and Vesnina reached the final, where they won against the American pair of Bethanie Mattek-Sands and Meghann Shaughnessy 6–4, 6–4.
</item 2>

<item 3>
French Open
The French Open (French: Championnats Internationaux de France de Tennis), also called Roland - Garros (French: (ʁɔlɑ̃ ɡaʁos)), is a major tennis tournament
held over two weeks between late May and early June at the Stade Roland - Garros in Paris, France. The venue is named after the French aviator Roland Garros. It
is the premier clay court tennis championship event in the world and the second of four annual Grand Slam tournaments, the other three being the Australian
Open, Wimbledon and the US Open. The French Open is currently the only Grand Slam event held on clay, and it is the zenith of the spring clay court season.
Because of the seven rounds needed for a championship, the slow - playing surface and the best - of - five - set men's singles matches (without a tiebreak in
the final set), the event is widely considered to be the most physically demanding tennis tournament in the world.
</item 3>

<item 4>
2015 Wimbledon Championships
Serena Williams won her sixth Wimbledon and 21st major title, defeating first - time finalist Garbiñe Muguruza in the final, 6 -- 4, 6 -- 4. She also achieved
her second non-calendar year Grand Slam after winning the 2014 US Open, 2015 Australian Open and 2015 French Open. With this win, Williams also became the
oldest woman to win a Grand Slam singles title in the Open Era at 33 years and 289 days old by 26 days, beating Martina Navratilova, who won the 1990 Wimbledon
Championships at 33 years and 263 days old.
</item 4>

<item 5>
Graham Oberlin-Brown
Graham Oberlin-Brown (born 8 February 1988) is a New Zealand rower. In 2006 (aged 18) along with Peter Taylor he became the Under 23 World Champion in the men's
lightweight double sculls, and in doing so set a new world under 23 best time. In 2008 Oberlin-Brown won his second Under 23 World Championship in the men's
lightweight single (aged 20). At the 2010 World Rowing Championships, he won a silver medal in the lightweight men's pair partnering with James Lassche.
Oberlin-Brown represented New Zealand in rowing from 2006 to 2012.
</item 5>

<item 6>
Marko Jevtović
Marko Jevtović (, born 5 January 1987 in Belgrade, SR Serbia, Yugoslavia) is a Serbian table tennis player. At the 2009 Summer Universiade, he won a bronze
medal in the Men's doubles. He competed at the 2012 Summer Olympics in the Men's singles, but was defeated in the first round.
</item 6>

<item 7>
US Open (tennis)
In 1978 the tournament moved from the West Side Tennis Club, Forest Hills, Queens to the larger USTA National Tennis Center in Flushing Meadows, Queens, three
miles to the north. In the process, the tournament switched the court surface from clay, used in the last three years at Forest Hills, to hard courts. Jimmy
Connors is the only individual to have won US Open singles titles on all three surfaces (grass, clay, hardcourt), while Chris Evert is the only woman to win on
two surfaces (clay, hardcourt). The US Open is the only Grand Slam tournament that has been played every year since its inception. During the 2006 US Open, the
complex was renamed the USTA Billie Jean King National Tennis Center in honor of four - time tournament champion and women's tennis pioneer Billie Jean King.
</item 7>

<item 8>
1992 BMW Open
The 1992 BMW Open was an Association of Tennis Professionals men's tennis tournament held in Munich, Germany. It was the 76th edition of the edition of the
tournament and was held from 27 April through 4 May 1992. Magnus Larsson won the singles title.
</item 8>

<item 9>
Australian Open
The Australian Open is a tennis tournament held annually over the last fortnight of January in Melbourne, Australia. First held in 1905, the tournament is
chronologically the first of the four Grand Slam tennis events of the year -- the other three being the French Open, Wimbledon and the US Open. It features
men's and women's singles; men's, women's and mixed doubles and junior's championships; as well as wheelchair, legends and exhibition events. Prior to 1988 the
tournament had been played on grass courts, but since then two types of hardcourt surfaces have been used at Melbourne Park -- green coloured Rebound Ace up to
2007 and, afterwards, blue Plexicushion.
</item 9>

<item 10>
2018 U.S. Open (golf)
The 2018 United States Open Championship was the 118th U.S. Open, held June 14 -- 17 at Shinnecock Hills Golf Club in Shinnecock Hills, New York, about eighty
miles (130 km) east of New York City on Long Island; it was the fifth time the U.S. Open was held at this course.
</item 10>

<item 11>
Mahmoud Karim
Mahmoud el Karim (1916–1999) was a squash player from Egypt. He won the British Open men's title four consecutive times from 1947–1950.
</item 11>

<item 12>
2010 Sony Ericsson Open – Men's Singles
Andy Roddick beat Tomáš Berdych 7–5, 6–4 to win his first Masters 1000 event since 2006. It was his second title at the Sony Ericsson Open and his second title
of 2010.
</item 12>

<item 13>
2016 Wimbledon Championships
Novak Djokovic was the two - time defending champion in the Gentlemen's Singles, but he lost in the third round to Sam Querrey, ending a 30 - match winning
streak in Grand Slams and Djokovic's hopes of becoming the first man to achieve the golden calendar slam. The Gentlemen's Singles title was won by Andy Murray.
Serena Williams successfully defended her Ladies' Singles title and equaled Steffi Graf's Open Era record of 22 major singles titles.
</item 13>

<item 14>
US Open (tennis)
The US Open is held annually, starting on the last Monday in August, and lasting for two weeks into September, with the middle weekend coinciding with the Labor
Day holiday. The main tournament consists of five event championships: men's and women's singles, men's and women's doubles, and mixed doubles, with additional
tournaments for senior, junior, and wheelchair players. Since 1978, the tournament has been played on acrylic hard courts at the USTA Billie Jean King National
Tennis Center in Flushing Meadows -- Corona Park, Queens, New York City. The US Open is owned and organized by the United States Tennis Association (USTA), a
not - for - profit organization. Net proceeds from ticket sales, sponsorships, and television deals are used to promote the development of tennis in the United
States.
</item 14>

<item 15>
1999 Wimbledon Championships – Men's Singles
Pete Sampras successfully defended his title, defeating Andre Agassi in the final, 6–3, 6–4, 7–5 to win the Gentlemen's Singles tennis title at the 1999
Wimbledon Championships. With this win, his sixth at Wimbledon, Sampras broke Björn Borg's then open era record of five Wimbledon titles, and equalled Roy
Emerson's then record of twelve Grand Slam titles. Sampras' victory over Agassi in the final is often cited as one of the greatest performances in a Wimbledon
final. However, despite his victory, Sampras lost his No. 1 ranking when the ATP rankings were updated a day later to Agassi, who in addition to his run to the
Wimbledon Final, had recently won the 1999 French Open.
</item 15>

<item 16>
The Championships, Wimbledon
In 1884, the club added Ladies' Singles and Gentlemen's Doubles competitions. Ladies' Doubles and Mixed Doubles events were added in 1913. Until 1922, the
reigning champion had to play only in the final, against whomever had won through to challenge him / her. As with the other three Major or Grand Slam events,
Wimbledon was contested by top - ranked amateur players, professional players were prohibited from participating. This changed with the advent of the open era
in 1968. No British man won the singles event at Wimbledon between Fred Perry in 1936 and Andy Murray in 2013, while no British woman has won since Virginia
Wade in 1977, although Annabel Croft and Laura Robson won the Girls' Championship in 1984 and 2008 respectively. The Championship was first televised in 1937.
</item 16>

<item 17>
Andy Roddick
In 2015, Roddick played for the Austin Aces in World Team Tennis. This was his eighth season in World Team Tennis and the fifth team for which he has played. He
was also the 2015 Champion of the QQQ Champions Series; a feat that he repeated again in 2017.
</item 17>

<item 18>
Giorgi Chantouria
Giorgi Chantouria (, ; born January 23, 1989) is a former tennis player from Georgia, who played on the ITF Futures tournaments and Davis Cup.
</item 18>

<item 19>
Édouard Roger-Vasselin
Édouard Roger-Vasselin (; born 28 November 1983) is a male tennis player from France. He won the men's doubles title at Roland Garros in 2014, partnering Julien
Benneteau. He is the son of 1983 French Open semifinalist Christophe Roger-Vasselin.
</item 19>

<item 20>
1990 US Open (tennis)
The 1990 US Open was a tennis tournament played on outdoor hard courts at the USTA National Tennis Center in New York City in the United States. It was the
110th edition of the US Open and was held from August 27 to September 9, 1990.
</item 20>

<item 21>
2018 US Open – Men's Singles
Men's Singles 2018 US Open Champion Novak Djokovic Runner - up Juan Martín del Potro Final score 6 -- 3, 7 -- 6, 6 -- 3 Details Draw 128 (16 Q / 8 WC) Seeds 32
Events Singles men women boys girls Doubles men women mixed boys girls Legends men women mixed WC Singles men women quad WC Doubles men women quad ← 2017 US
Open 2019 →
</item 21>

<item 22>
Table tennis at the 2012 Summer Olympics – Men's singles
The men's singles table tennis event was part of the table tennis programme at the 2012 Summer Olympics in London. The event took place from Saturday 28 July to
Thursday 2 August 2012 at ExCeL London. The tournament was a single elimination tournament with a third place playoff played between the two losing
semi-finalists. In the 2008 event all three medals were won by Chinese athletes with Ma Lin taking gold.
</item 22>

<item 23>
1993 US Open – Men's Doubles
The Men's Doubles tournament at the 1993 US Open was held from August 30 to September 12, 1993, on the outdoor hard courts at the USTA National Tennis Center in
New York City, United States. Ken Flach and Rick Leach won the title, defeating Karel Nováček and Martin Damm in the final.
</item 23>

<item 24>
2017 US Open – Women's Singles
Women's Singles 2017 US Open Champion Sloane Stephens Runner - up Madison Keys Final score 6 -- 3, 6 -- 0 Details Draw 128 (16 Q / 8 WC) Seeds 32 Events Singles
men women boys girls Doubles men women mixed boys girls Legends men women mixed WC Singles men women quad WC Doubles men women quad ← 2016 US Open 2018 →
</item 24>

<item 25>
1995 Open 13
The 1995 Open 13 was a men's Association of Tennis Professionals tennis tournament held in Marseille, France and played on indoor carpet courts. The event was
part of the World Series of the 1995 ATP Tour. It was the third edition of the tournament and was held from 6 February to 13 February 1995. Boris Becker won the
singles title.
</item 25>

<item 26>
2011 Valencia Open 500 – Doubles
Andy Murray and Jamie Murray were the defending champions but decided to participate at Basel instead. The brothers Bob and Mike Bryan became the new champions,
defeating Eric Butorac and Jean-Julien Rojer in the final.
</item 26>

<item 27>
2015 Wimbledon Championships
The 2015 Wimbledon Championships was a Grand Slam tennis tournament which took place at the All England Lawn Tennis and Croquet Club in Wimbledon, London,
United Kingdom, from 29 June to 12 July 2015.
</item 27>

<item 28>
2018 French Open – Men's Singles
Men's Singles 2018 French Open Champion Rafael Nadal Runner - up Dominic Thiem Final score 6 -- 4, 6 -- 3, 6 -- 2 Details Draw 128 (16 Q / 8 WC) Seeds 32 Events
Singles men women boys girls Doubles men women mixed boys girls Legends − 45 45 + women WC Singles men women WC Doubles men women ← 2017 French Open 2019 →
</item 28>

<item 29>
Barney Stinson
Barney has three half - siblings: James (played by Wayne Brady), from his mother's side, a gay African American who is married to a man, with whom he has an
adopted son and daughter (as revealed in the season seven episode ``The Rebound Girl ''); Carly (played by Ashley Benson), a university student from his
father's side with whom Ted has a one - night stand in`` Ring Up!'', and Jerome Jr. (JJ), from his father's side, who is 11. He also has a female cousin named
Leslie, with whom he accidentally grinds in a nightclub, as seen in the episode ``Okay Awesome ''.
</item 29>

<item 30>
Roger Federer
Federer has won a record eight Wimbledon titles, a joint - record six Australian Open titles, a record five consecutive US Open titles, and one French Open
title. He is one of eight men to have captured a career Grand Slam. Federer has reached a record 30 men's singles Grand Slam finals, including 10 in a row from
the 2005 Wimbledon Championships to the 2007 US Open. He reached the semifinals at 23 consecutive Grand Slam tournaments, from the 2004 Wimbledon Championships
through to the 2010 Australian Open. Federer has also won a record six ATP Finals, 27 ATP World Tour Masters 1000 titles, and a record 20 ATP World Tour 500
titles. Given these achievements, many players and analysts consider Federer the greatest tennis player of all time.
</item 30>

<item 31>
2012 US Open – Men's singles final
The 2012 US Open Men's Singles final was the championship tennis match of the Men's Singles tournament at the 2012 US Open. In the final, Andy Murray defeated
defending champion Novak Djokovic 7 -- 6, 7 -- 5, 2 -- 6, 3 -- 6, 6 -- 2 to win the match. It was the equal - longest US Open men's final in history, lasting 4
hours and 54 minutes (equalling the 1988 US Open final played by Ivan Lendl and Mats Wilander), and the equal second - longest men's final in the Open era, only
behind the 2012 Australian Open final. By winning the 2012 US Open, Murray became the first British man since Fred Perry in 1936 to win a Grand Slam singles
title, and the first British man in the Open Era to do so. The match is a significant part of the rivalry between the two players. This match also marked a
milestone for Murray, as it was his 100th match win at a grand slam tournament.
</item 31>

<item 32>
New York City
The annual United States Open Tennis Championships is one of the world's four Grand Slam tennis tournaments and is held at the National Tennis Center in
Flushing Meadows-Corona Park, Queens. The New York Marathon is one of the world's largest, and the 2004–2006 events hold the top three places in the marathons
with the largest number of finishers, including 37,866 finishers in 2006. The Millrose Games is an annual track and field meet whose featured event is the
Wanamaker Mile. Boxing is also a prominent part of the city's sporting scene, with events like the Amateur Boxing Golden Gloves being held at Madison Square
Garden each year. The city is also considered the host of the Belmont Stakes, the last, longest and oldest of horse racing's Triple Crown races, held just over
the city's border at Belmont Park on the first or second Sunday of June. The city also hosted the 1932 U.S. Open golf tournament and the 1930 and 1939 PGA
Championships, and has been host city for both events several times, most notably for nearby Winged Foot Golf Club.
</item 32>

<item 33>
2017 French Open – Women's Singles
Women's Singles 2017 French Open Champion Jeļena Ostapenko Runner - up Simona Halep Final score 4 -- 6, 6 -- 4, 6 -- 3 Events Singles men women boys girls
Doubles men women mixed boys girls Legends − 45 45 + women WC Singles men women WC Doubles men women ← 2016 French Open 2018 →
</item 33>

<item 34>
Flavio Cipolla
Flavio Cipolla (born 20 October 1983) is a professional tennis player on the ATP Tour from Italy. He reached the second round at the French Open of 2007, where
he lost to Rafael Nadal. He reached the 3rd round of the 2008 US Open. His career high rank is No. 70, achieved on 23 April 2012.
</item 34>

<item 35>
List of Grand Slam women's doubles champions
Titles Players 31 / Martina Navratilova 21 Louise Brough Clapp, Margaret Osborne duPont, Pam Shriver 19 Margaret Court 18 / / Natasha Zvereva 17 Elizabeth Ryan,
/ Gigi Fernández 16 Billie Jean King 14 Doris Hart, Serena Williams, Venus Williams 13 Darlene Hard, Martina Hingis 12 Shirley Fry Irvin, Thelma Coyne Long,
Jana Novotná 11 Sarah Palfrey Cooke, Maria Bueno 10 Nancye Wynne Bolton, Virginia Ruano Pascual 9 Helen Wills Moody, Simonne Mathieu, Rosemary Casals, Helena
Suková 8 Suzanne Lenglen, Judy Tegart Dalton, Paola Suárez 7 Juliette Atkinson, Hazel Hotchkiss Wightman, Lesley Turner Bowrey, Françoise Dürr 6 Mary Browne,
Alice Marble, Evonne Goolagong Cawley, Betty Stöve, Arantxa Sánchez Vicario, Lisa Raymond 5 Daphne Akhurst Cozens, Althea Gibson, Renée Schuurman,
</item 35>

<item 36>
2017 Open Championship
2017 Open Championship Tournament information Dates 20 -- 23 July 2017 Location Southport, England Course (s) Royal Birkdale Golf Club Organized by The R&A Tour
(s) European Tour PGA Tour Japan Golf Tour Statistics Par 70 Length 7,156 yards (6,543 m) Field 156 players, 77 after cut Cut 145 (+ 5) Prize fund US
$10,250,000 €8,935,572 £7,890,000 (est.) Winner's share $1,845,000 €1,608,403 £1,420,000 (est.) Champion Jordan Spieth 268 (− 12) ← 2016 2018 →
</item 36>

<item 37>
2015 Australian Open – Men's Singles
Men's Singles 2015 Australian Open Champion Novak Djokovic Runner - up Andy Murray Final score 7 -- 6, 6 -- 7, 6 -- 3, 6 -- 0 Details Draw 128 (16 Q / 8 WC)
Seeds 32 Events Singles men women boys girls Doubles men women mixed boys girls Legends men women mixed WC Singles men women quad WC Doubles men women quad ←
2014 Australian Open 2016 →
</item 37>

<item 38>
The Championships, Wimbledon
In 1884, the club added Ladies' Singles and Gentlemen's Doubles competitions. Ladies' Doubles and Mixed Doubles events were added in 1913. Until 1922, the
reigning champion had to play only in the final, against whomever had won through to challenge him/her. As with the other three Major or Grand Slam events,
Wimbledon was contested by top-ranked amateur players; professional players were prohibited from participating. This changed with the advent of the open era in
1968. No British man won the singles event at Wimbledon between Fred Perry in 1936 and Andy Murray in 2013, while no British woman has won since Virginia Wade
in 1977, although Annabel Croft and Laura Robson won the Girls' Championship in 1984 and 2008 respectively. The Championship was first televised in 1937.
</item 38>

<item 39>
2017 Australian Open – Men's Singles
Men's Singles 2017 Australian Open Champion Roger Federer Runner - up Rafael Nadal Final score 6 -- 4, 3 -- 6, 6 -- 1, 3 -- 6, 6 -- 3 Details Draw 128 (16 Q / 8
WC) Seeds 32 Events Singles men women boys girls Doubles men women mixed boys girls Legends men women mixed WC Singles men women quad WC Doubles men women quad
← 2016 Australian Open 2018 →
</item 39>

<item 40>
2018 Wimbledon Championships
2018 Wimbledon Championships Date 2 -- 15 July Edition 132nd Grand Slam (ITF) Draw 128S / 64D / 48XD Prize money £34,000,000 Surface Grass Location Church Road
SW19, Wimbledon, London,
</item 40>

<item 41>
2018 Australian Open – Men's Singles
Men's Singles 2018 Australian Open Champion Roger Federer Runner - up Marin Čilić Final score 6 -- 2, 6 -- 7, 6 -- 3, 3 -- 6, 6 -- 1 Details Draw 128 (16 Q / 8
WC) Seeds 32 Events Singles men women boys girls Doubles men women mixed boys girls Legends men women mixed WC Singles men women quad WC Doubles men women quad
← 2017 Australian Open 2019 →
</item 41>

<item 42>
2017 Wimbledon Championships – Men's Singles
Roger Federer achieved his record eighth Wimbledon and 19th Grand Slam men's singles title, defeating Marin Čilić in the final, 6 -- 3, 6 -- 1, 6 -- 4. Federer
thus became the only male player to win the Wimbledon singles title eight times, as well as only the second man in the Open era, after Björn Borg in 1976, to
win Wimbledon without losing a set. This was Federer's 70th appearance at a Grand Slam, tying the record for male players and a record - breaking 11th men's
singles final at the same Grand Slam tournament. In addition, by virtue of his third - round win over Mischa Zverev, Federer won his 317th Grand Slam singles
match, surpassing Serena Williams' record of 316 match wins and giving him the all - time record for the most Grand Slam singles wins by any player, male or
female. The tournament marked the fifth time that Nadal and Federer won the French Open and Wimbledon respectively in the same year.
</item 42>

<item 43>
2017 Wimbledon Championships – Men's Singles
Men's Singles 2017 Wimbledon Championships Champion Roger Federer Runner - up Marin Čilić Final score 6 -- 3, 6 -- 1, 6 -- 4 Details Draw 128 (16 Q / 8 WC)
Seeds 32 Events Singles men women boys girls Doubles men women mixed boys girls Legends men women seniors WC Doubles men women ← 2016 Wimbledon Championships
2018 →
</item 43>

<item 44>
British Masters
The event returned in 2015, being played at Woburn and hosted by golfer Ian Poulter. The 2016 edition was played at The Grove and hosted by Luke Donald. The
2017 tournament was played at Close House Golf Club and hosted by Lee Westwood. The 2018 tournament was played at Walton Heath Golf Club and hosted by Justin
Rose.
</item 44>

<item 45>
2018 Wimbledon Championships
000,000 Surface Grass Location Church Road SW19, Wimbledon, London, United Kingdom Venue All England Lawn Tennis and Croquet Club Champions Men's Singles Novak
Djokovic Women's Singles Angelique Kerber Men's Doubles Mike Bryan / Jack Sock Women's Doubles Barbora Krejčíková / Kateřina Siniaková Mixed Doubles Alexander
Peya / Nicole Melichar Boys' Singles Tseng Chun - hsin Girls' Singles Iga Świątek Boys' Doubles Yankı Erel / Otto Virtanen Girls' Doubles Wang Xinyu / Wang Xiyu
Gentlemen's Invitation Doubles Tommy Haas / Mark Philippoussis Ladies' Invitation Doubles Kim Clijsters / Rennae Stubbs Senior Gentlemen's Invitation Doubles
Jonas Björkman / Todd Woodbridge Wheelchair Men's Singles Stefan Olsson Wheelchair Women's Singles Diede de Groot Wheelchair Men's Doubles Alfie Hewett / Gordon
Reid Wheelchair Women's Doubles Diede de Groot / Yui Kamiji Wheelchair Quad Doubles Andrew Lapthorne / David Wagner ← 2017 Wimbledon Championships 2019 →
</item 45>

<item 46>
1980 Wimbledon Championships – Men's singles final
The 1980 Wimbledon Men's Singles final was the championship tennis match of the Men's Singles tournament at the 1980 Wimbledon Championships. In the final,
Björn Borg defeated John McEnroe 1 -- 6, 7 -- 5, 6 -- 3, 6 -- 7, 8 -- 6 to win the match. It was regarded at the time as the greatest match ever played. It
would be another 28 years before the 2008 Wimbledon men's singles final between Roger Federer and Rafael Nadal would rival the match as the greatest ever
played.
</item 46>

<item 47>
2018 U.S. Open (golf)
2018 U.S. Open Tournament information Dates June 14 -- 17, 2018 Location Shinnecock Hills, New York Course (s) Shinnecock Hills Golf Club Organized by USGA Tour
(s) PGA Tour European Tour Japan Golf Tour Statistics Par 70 Length 7,440 yards (6,800 m) Field 156 players, 67 after cut Cut 148 (+ 8) Prize fund $12,000,000
€10,244,150 Winner's share $2,160,000 €1,843,947 Champion Brooks Koepka 281 (+ 1) ← 2017 2019 →
</item 47>

<item 48>
2017 French Open – Men's Singles
Men's Singles 2017 French Open Champion Rafael Nadal Runner - up Stan Wawrinka Final score 6 -- 2, 6 -- 3, 6 -- 1 Details Draw 128 (16 Q / 8 WC) Seeds 32 Events
Singles men women boys girls Doubles men women mixed boys girls Legends − 45 45 + women WC Singles men women WC Doubles men women ← 2016 French Open 2018 →
</item 48>

<item 49>
2011 Wimbledon Championships
The 2011 Wimbledon Championships was a tennis tournament played on grass courts at the All England Lawn Tennis and Croquet Club in Wimbledon, London in England.
It was the 125th edition of the Wimbledon Championships and were held from 20 June to 3 July 2011. It was the third Grand Slam tennis event of the year and was
part of the ATP World Tour, the WTA Tour, the ITF Junior Tour and the NEC Tour. The championships were organised by the All England Lawn Tennis and Croquet Club
and the International Tennis Federation.
</item 49>

<item 50>
1992 US Open – Women's Doubles
Pam Shriver and Natasha Zvereva were the defending champions but they competed with different partners that year, Shriver with Martina Navratilova and Zvereva
with Gigi Fernández.
</item 50>
=== END ITEM id=5c9ebe8ad7b6c80f ===
