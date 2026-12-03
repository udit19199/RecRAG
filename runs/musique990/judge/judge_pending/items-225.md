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

=== ITEM id=d5a02059de717a8e ===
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
Prime Minister of Jamaica
The Prime Minister of Jamaica is Jamaica's head of government, currently Andrew Holness. Holness, as leader of the governing Jamaica Labour Party (JLP), was
sworn in as Prime Minister on 3 March 2016, succeeding People's National Party (PNP) leader Portia Simpson - Miller. This was a result of the JLP's victory in
Jamaica's 25 February 2016 general election.
</item 1>

<item 2>
Primus inter pares
Various modern figures such as the Chair of the Federal Reserve, the prime minister of parliamentary regimes, the Federal President of Switzerland, the Chief
Justice of the United States, the Archbishop of Canterbury of the Anglican Communion and the Ecumenical Patriarch of the Eastern Orthodox Church fall under both
senses: bearing higher status and various additional powers while remaining still merely equal to their peers in important senses.
</item 2>

<item 3>
Victorian era
Victorian era 1837 -- 1901 Queen Victoria by Bassano (1887) Preceded by Regency era Followed by Edwardian era Monarch Victoria Leader (s) Lord Melbourne Sir
Robert Peel Lord John Russell Lord Derby Lord Aberdeen Lord Palmerston Benjamin Disraeli William Ewart Gladstone Lord Salisbury Lord Rosebery
</item 3>

<item 4>
Saint Helena
There are fifteen seats in the Legislative Council of Saint Helena, a unicameral legislature, in addition to a Speaker and a Deputy Speaker. Twelve of the
fifteen members are elected in elections held every four years. The three ex officio members are the Chief Secretary, Financial Secretary and Attorney General.
The Executive Council is presided over by the Governor, and consists of three ex officio officers and five elected members of the Legislative Council appointed
by the Governor. There is no elected Chief Minister, and the Governor acts as the head of government. In January 2013 it was proposed that the Executive Council
would be led by a "Chief Councillor" who would be elected by the members of the Legislative Council and would nominate the other members of the Executive
Council. These proposals were put to a referendum on 23 March 2013 where they were defeated by 158 votes to 42 on a 10% turnout.
</item 4>

<item 5>
House of Representatives (Nigeria)
The current House of Representatives, formed following elections held in April 2015, has a total of 360 members who are elected in single - member
constituencies using the simple majority (or first - past - the - post) system. Members serve four - year terms. The Speaker of the Nigerian House of
Representatives is the presiding officer of the house.
</item 5>

<item 6>
Estonia
The Prime Minister has the right to appoint a maximum of three such ministers, as the limit of ministers in one government is fifteen. It is also known as the
cabinet. The cabinet carries out the country's domestic and foreign policy, shaped by parliament; it directs and co-ordinates the work of government
institutions and bears full responsibility for everything occurring within the authority of executive power. The government, headed by the Prime Minister, thus
represents the political leadership of the country and makes decisions in the name of the whole executive power.
</item 6>

<item 7>
Iran
The President is responsible for the implementation of the Constitution and for the exercise of executive powers, except for matters directly related to the
Supreme Leader, who has the final say in all matters. The President appoints and supervises the Council of Ministers, coordinates government decisions, and
selects government policies to be placed before the legislature. Eight Vice-Presidents serve under the President, as well as a cabinet of twenty-two ministers,
who must all be approved by the legislature.
</item 7>

<item 8>
List of leaders of the Soviet Union
Under the 1977 Constitution of the Union of Soviet Socialist Republics (USSR), the Chairman of the Council of Ministers was the head of government and the
Chairman of the Presidium of the Supreme Soviet was the head of state. The office of the Chairman of the Council of Ministers was comparable to a prime minister
in the First World, whereas the office of the Chairman of the Presidium was comparable to a president in the First World. In the Soviet Union's seventy - year
history there was no official leader of the Soviet Union office, but during most of that era there was a de facto top leader who usually led the country through
the office of the Premier or the office of the General Secretary of the Communist Party of the Soviet Union (CPSU). In the ideology of Vladimir Lenin the head
of the Soviet state was a collegiate body of the vanguard party (see What Is to Be Done?).
</item 8>

<item 9>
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
</item 9>

<item 10>
History of Australia
Politically, Robert Menzies and the Liberal Party of Australia dominated much of the immediate post war era, defeating the Labor government of Ben Chifley in
1949, in part over a Labor proposal to nationalise banks and following a crippling coal strike led by the Australian Communist Party. Menzies became the
country's longest-serving Prime Minister and the Liberal party, in coalition with the rural based Country Party, won every federal election until 1972.
</item 10>

<item 11>
Indian National Congress
From 2004 to 2014, the Congress - led United Progressive Alliance, a coalition of several regional parties, formed the Indian government, and was headed by
Prime Minister Manmohan Singh. The leader of the party during the period, Sonia Gandhi has served the longest term as the president of the party. As of March
2018, the party is in power in three states: Punjab, Karnataka and Mizoram and the union territory of Puducherry.
</item 11>

<item 12>
Scottish Parliament
The election produced a majority SNP government, making this the first time in the Scottish Parliament where a party has commanded a parliamentary majority. The
SNP took 16 seats from Labour, with many of their key figures not returned to parliament, although Labour leader Iain Gray retained East Lothian by 151 votes.
The SNP took a further eight seats from the Liberal Democrats and one seat from the Conservatives. The SNP overall majority meant that there was sufficient
support in the Scottish Parliament to hold a referendum on Scottish independence.
</item 12>

<item 13>
Russia
Judiciary: The Constitutional Court, Supreme Court and lower federal courts, whose judges are appointed by the Federation Council on the recommendation of the
President, interpret laws and can overturn laws they deem unconstitutional.The president is elected by popular vote for a six-year term (eligible for a second
term, but not for a third consecutive term). Ministries of the government are composed of the Premier and his deputies, ministers, and selected other
individuals; all are appointed by the President on the recommendation of the Prime Minister (whereas the appointment of the latter requires the consent of the
State Duma). Leading political parties in Russia include United Russia, the Communist Party, the Liberal Democratic Party, and A Just Russia. In 2017, Russia
was ranked as 135th of 167 countries in the Democracy Index, compiled by The Economist Intelligence Unit, while the World Justice Project, as of 2014, ranked
Russia 80th of 99 countries surveyed in terms of rule of law.
</item 13>

<item 14>
Egypt
On 18 January 2014, the interim government successfully institutionalised a more secular constitution. The president is elected to a four-year term and may
serve 2 terms. The parliament may impeach the president. Under the constitution, there is a guarantee of gender equality and absolute freedom of thought. The
military retains the ability to appoint the national Minister of Defence for the next 8 years. Under the constitution, political parties may not be based on
"religion, race, gender or geography".
</item 14>

<item 15>
Scottish Parliament
The debating chamber of the Scottish Parliament has seating arranged in a hemicycle, which reflects the desire to encourage consensus amongst elected members.
There are 131 seats in the debating chamber. Of the total 131 seats, 129 are occupied by the Parliament's elected MSPs and 2 are seats for the Scottish Law
Officers – the Lord Advocate and the Solicitor General for Scotland, who are not elected members of the Parliament but are members of the Scottish Government.
As such the Law Officers may attend and speak in the plenary meetings of the Parliament but, as they are not elected MSPs, cannot vote. Members are able to sit
anywhere in the debating chamber, but typically sit in their party groupings. The First Minister, Scottish cabinet ministers and Law officers sit in the front
row, in the middle section of the chamber. The largest party in the Parliament sits in the middle of the semicircle, with opposing parties on either side. The
Presiding Officer, parliamentary clerks and officials sit opposite members at the front of the debating chamber.
</item 15>

<item 16>
Federalism
In Brazil, the fall of the monarchy in 1889 by a military coup d'état led to the rise of the presidential system, headed by Deodoro da Fonseca. Aided by
well-known jurist Ruy Barbosa, Fonseca established federalism in Brazil by decree, but this system of government would be confirmed by every Brazilian
constitution since 1891, although some of them would distort some of the federalist principles. The 1937 Constitution, for example, granted the federal
government the authority to appoint State Governors (called interventors) at will, thus centralizing power in the hands of President Getúlio Vargas. Brazil also
uses the Fonseca system to regulate interstate trade. Brazil is one of the biggest federal governments.
</item 16>

<item 17>
Estonia
Estonia is a parliamentary representative democratic republic in which the Prime Minister of Estonia is the head of government and which includes a multi-party
system. The political culture is stable in Estonia, where power is held between two and three parties that have been in politics for a long time. This situation
is similar to other countries in Northern Europe. The former Prime Minister of Estonia, Andrus Ansip, is also Europe's longest-serving Prime Minister (from 2005
until 2014). The current Estonian Prime Minister is Taavi Rõivas, who is the former Minister of Social Affairs and the head of the Estonian Reform Party.
</item 17>

<item 18>
Party leaders of the United States House of Representatives
In addition, the minority leader has a number of other institutional functions. For instance, the minority leader is sometimes statutorily authorized to appoint
individuals to certain federal entities; he or she and the majority leader each name three Members to serve as Private Calendar objectors; he or she is
consulted with respect to reconvening the House per the usual formulation of conditional concurrent adjournment resolutions; he or she is a traditional member
of the House Office Building Commission; he or she is a member of the United States Capitol Preservation Commission; and he or she may, after consultation with
the Speaker, convene an early organizational party caucus or conference. Informally, the minority leader maintains ties with majority party leaders to learn
about the schedule and other House matters and forges agreements or understandings with them insofar as feasible.
</item 18>

<item 19>
Conservative Party (UK)
The Conservative Party, officially the Conservative and Unionist Party, is a centre - right political party in the United Kingdom. It is currently the governing
party, having been so since the 2010 general election, where a coalition government with the Liberal Democrats was formed. In 2015, the Conservatives led by
David Cameron won a surprise majority and formed the first Conservative majority government since 1992. However, the 2017 snap election on Thursday 8 June
resulted in a hung parliament, and the Conservatives lost their parliamentary majority. They are reliant on the support of a Northern Irish political party, the
Democratic Unionist Party (DUP), in order to command a majority in the House of Commons through a confidence - and - supply deal. The party leader, Theresa May,
has served as both Leader of the Conservative Party and Prime Minister since 13 July 2016. It is the largest party in local government with 9,237 councillors.
The Conservative Party is one of the two major contemporary political parties in the United Kingdom, the other being its modern rival, the Labour Party.
</item 19>

<item 20>
Prime minister
In the UK, where devolved government is in place, the leaders of the Scottish, Northern Irish and Welsh Governments are styled First Minister. In India, The
Prime Minister is referred to as "Pradhan Mantri", meaning "prime minister". In Pakistan, the prime minister is referred to as "Wazir-e-Azam", meaning "Grand
Vizier".
</item 20>

<item 21>
Political party
More commonly, in cases where there are three or more parties, no one party is likely to gain power alone, and parties work with each other to form coalition
governments. This has been an emerging trend in the politics of the Republic of Ireland since the 1980s and is almost always the case in Germany on national and
state level, and in most constituencies at the communal level. Furthermore, since the forming of the Republic of Iceland there has never been a government not
led by a coalition (usually of the Independence Party and one other (often the Social Democratic Alliance). A similar situation exists in the Republic of
Ireland; since 1989, no one party has held power on its own. Since then, numerous coalition governments have been formed. These coalitions have been exclusively
led by one of either Fianna Fáil or Fine Gael. Political change is often easier with a coalition government than in one-party or two-party dominant
systems.[dubious – discuss] If factions in a two-party system are in fundamental disagreement on policy goals, or even principles, they can be slow to make
policy changes, which appears to be the case now in the U.S. with power split between Democrats and Republicans.
</item 21>

<item 22>
Balestrand
The mayor "(ordførar)" of a municipality in Norway is a representative of the majority party of the municipal council who is elected to lead the council. Harald
Offerdal of the Labour Party was elected mayor of Balestrand for the 2011–2015 term and re-elected to the 2015-2019 term.
</item 22>

<item 23>
Separation of powers
The term ``tripartite system ''is commonly ascribed to French Enlightenment political philosopher Baron de Montesquieu, although he did not use such a term. In
reality he referred to`` distribution'' of powers. In The Spirit of the Laws (1748), Montesquieu described the various forms of distribution of political power
among a legislature, an executive, and a judiciary. Montesquieu's approach was to present and defend a form of government which was not excessively centralized
in all its powers to a single monarch or similar ruler, form of government known then as ``aristocracy ''. He based this model on the Constitution of the Roman
Republic and the British constitutional system. Montesquieu took the view that the Roman Republic had powers separated so that no one could usurp complete
power. In the British constitutional system, Montesquieu discerned a separation of powers among the monarch, Parliament, and the courts of law.
</item 23>

<item 24>
Marshall Islands
Legislative power lies with the Nitijela. The upper house of Parliament, called the Council of Iroij, is an advisory body comprising twelve tribal chiefs. The
executive branch consists of the President and the Presidential Cabinet, which consists of ten ministers appointed by the President with the approval of the
Nitijela. The twenty-four electoral districts into which the country is divided correspond to the inhabited islands and atolls. There are currently four
political parties in the Marshall Islands: Aelon̄ Kein Ad (AKA), United People's Party (UPP), Kien Eo Am (KEA) and United Democratic Party (UDP). Rule is shared
by the AKA and the UDP. The following senators are in the legislative body:
</item 24>

<item 25>
Ordinance (India)
Ordinances are laws that are promulgated by the President of India on the recommendation of the Union Cabinet. They can only be issued when Parliament is not in
session. They enable the Indian government to take immediate legislative action. Ordinances cease to operate either if Parliament does not approve of them
within six weeks of reassembly, or if disapproving resolutions are passed by both Houses. It is also compulsory for a session of Parliament to be held within
one months.
</item 25>

<item 26>
Congress of Deputies
The deputies' term of office finishes four years after their election or when the Cortes are dissolved, which can take place jointly or separately with the
dissolution of the Senate. The dissolution's right belongs to the Monarch who exercises it by request of the President of the Government after the deliberation
of the Council of Ministers and under its sole responsibility. The dissolution of the Cortes also takes place if there is a failed legislature or two months
after a failed investiture session, in this case the Sovereign dissolves the house with the countersign of the President of the Congress of Deputies. During
their mandate, the deputies have some guarantees and privileges in order to carry their responsibilities out according to Section 97 of the Spanish
Constitution.
</item 26>

<item 27>
Scottish Parliament
The party, or parties, that hold the majority of seats in the Parliament forms the Scottish Government. In contrast to many other parliamentary systems,
Parliament elects a First Minister from a number of candidates at the beginning of each parliamentary term (after a general election). Any member can put their
name forward to be First Minister, and a vote is taken by all members of Parliament. Normally, the leader of the largest party is returned as First Minister,
and head of the Scottish Government. Theoretically, Parliament also elects the Scottish Ministers who form the government of Scotland and sit in the Scottish
cabinet, but such ministers are, in practice, appointed to their roles by the First Minister. Junior ministers, who do not attend cabinet, are also appointed to
assist Scottish ministers in their departments. Most ministers and their juniors are drawn from amongst the elected MSPs, with the exception of Scotland's Chief
Law Officers: the Lord Advocate and the Solicitor General. Whilst the First Minister chooses the ministers – and may decide to remove them at any time – the
formal appointment or dismissal is made by the Sovereign.
</item 27>

<item 28>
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
</item 28>

<item 29>
Majority leader
In the United States House of Representatives, the majority leader is elected by U.S. Congressmen in the political party holding the largest number of seats in
the House. While the responsibilities vary depending upon the political climate, the Majority Leader of the United States House of Representatives typically
sets the floor agenda and oversees the committee chairmen.
</item 29>

<item 30>
Samoa
Fiame Mata'afa Faumuina Mulinu’u II, one of the four highest-ranking paramount chiefs in the country, became Samoa's first Prime Minister. Two other paramount
chiefs at the time of independence were appointed joint heads of state for life. Tupua Tamasese Mea'ole died in 1963, leaving Malietoa Tanumafili II sole head
of state until his death on 11 May 2007, upon which Samoa changed from a constitutional monarchy to a parliamentary republic de facto. The next Head of State,
Tuiatua Tupua Tamasese Efi, was elected by the legislature on 17 June 2007 for a fixed five-year term, and was re-elected unopposed in July 2012.
</item 30>

<item 31>
Scottish Parliament
Several procedures enable the Scottish Parliament to scrutinise the Government. The First Minister or members of the cabinet can deliver statements to
Parliament upon which MSPs are invited to question. For example, at the beginning of each parliamentary year, the First Minister delivers a statement to the
chamber setting out the Government's legislative programme for the forthcoming year. After the statement has been delivered, the leaders of the opposition
parties and other MSPs question the First Minister on issues related to the substance of the statement.
</item 31>

<item 32>
Minority governments in Canada
In Canada's parliamentary system of responsible government, minority governments occur when no party has a majority of seats in the legislature. Typically, but
not necessarily, the party with a plurality of seats forms the government. In a minority situation, governments must rely on the support of other parties to
stay in power, providing less stability than a majority government. In Canada, political parties rarely form official coalition governments to form a majority.
</item 32>

<item 33>
Kenya
Kenya is a presidential representative democratic republic. The president is both the head of state and head of government, and of a multi-party system.
Executive power is exercised by the government. Legislative power is vested in both the government and the National Assembly and the Senate. The Judiciary is
independent of the executive and the legislature. There was growing concern especially during former president Daniel arap Moi's tenure that the executive was
increasingly meddling with the affairs of the judiciary.Kenya has a high degree of corruption according to Transparency International's Corruption Perception
Index (CPI), a metric which attempts to gauge the prevalence of public sector corruption in various countries. In 2012, the nation placed 139th out of 176 total
countries in the CPI, with a score of 27/100. However, there are several rather significant developments with regards to curbing corruption from the Kenyan
government, for instance, the establishment of a new and independent Ethics and Anti-Corruption Commission (EACC).
</item 33>

<item 34>
Greece
According to the Constitution, executive power is exercised by the President of the Republic and the Government. From the Constitutional amendment of 1986 the
President's duties were curtailed to a significant extent, and they are now largely ceremonial; most political power thus lies in the hands of the Prime
Minister. The position of Prime Minister, Greece's head of government, belongs to the current leader of the political party that can obtain a vote of confidence
by the Parliament. The President of the Republic formally appoints the Prime Minister and, on his recommendation, appoints and dismisses the other members of
the Cabinet.
</item 34>

<item 35>
Israel
Israel operates under a parliamentary system as a democratic republic with universal suffrage. A member of parliament supported by a parliamentary majority
becomes the prime minister—usually this is the chair of the largest party. The prime minister is the head of government and head of the cabinet. Israel is
governed by a 120-member parliament, known as the Knesset. Membership of the Knesset is based on proportional representation of political parties, with a 3.25%
electoral threshold, which in practice has resulted in coalition governments.
</item 35>

<item 36>
President of the European Parliament
President of the European Parliament Logo of the Parliament Flag of the EU Incumbent Antonio Tajani since 17 January 2017 European Parliament Institutions of
the European Union Style Mr. President (When addressed in the Parliament) Status Presiding officer Member of European Parliament Residence Louise Weiss building
Seat Strasbourg, France Appointer European Parliament Term length Two years and six months, renewable once Inaugural holder Paul Henri Spaak / Robert Schuman
Formation 1952 / 1958 Deputy Vice President of the European Parliament Website europarl.europa.eu
</item 36>

<item 37>
States of Germany
The Basic Law of the Federal Republic of Germany, the federal constitution, stipulates that the structure of each Federal State's government must "conform to
the principles of republican, democratic, and social government, based on the rule of law" (Article 28). Most of the states are governed by a cabinet led by a
Ministerpräsident (Minister-President), together with a unicameral legislative body known as the Landtag (State Diet). The states are parliamentary republics
and the relationship between their legislative and executive branches mirrors that of the federal system: the legislatures are popularly elected for four or
five years (depending on the state), and the Minister-President is then chosen by a majority vote among the Landtag's members. The Minister-President appoints a
cabinet to run the state's agencies and to carry out the executive duties of the state's government.
</item 37>

<item 38>
Manmohan Singh
Manmohan Singh (; born 26 September 1932) is an Indian economist and politician who served as the Prime Minister of India from 2004 to 2014. The first Sikh in
office, Singh was also the first prime minister since Jawaharlal Nehru to be re-elected after completing a full five-year term.
</item 38>

<item 39>
Queen Victoria
Victoria was pleased when Gladstone resigned in 1885 after his budget was defeated. She thought his government was "the worst I have ever had", and blamed him
for the death of General Gordon at Khartoum. Gladstone was replaced by Lord Salisbury. Salisbury's government only lasted a few months, however, and Victoria
was forced to recall Gladstone, whom she referred to as a "half crazy & really in many ways ridiculous old man". Gladstone attempted to pass a bill granting
Ireland home rule, but to Victoria's glee it was defeated. In the ensuing election, Gladstone's party lost to Salisbury's and the government switched hands
again.
</item 39>

<item 40>
1959 PAP prime ministerial election
This is the only Prime Ministerial Election in Singapore history. The People's Action Party Central Executive Committee met on the victory of the 1959
Singaporean general election to elect a Prime Minister. At the end of the election, Lee Kuan Yew won by a mere 1 vote, that was voted by the then party Chairman
Toh Chin Chye
</item 40>

<item 41>
Victoria (Australia)
The Premier of Victoria is the leader of the political party or coalition with the most seats in the Legislative Assembly. The Premier is the public face of
government and, with cabinet, sets the legislative and political agenda. Cabinet consists of representatives elected to either house of parliament. It is
responsible for managing areas of government that are not exclusively the Commonwealth's, by the Australian Constitution, such as education, health and law
enforcement. The current Premier of Victoria is Daniel Andrews.
</item 41>

<item 42>
Two-party system
A two - party system is a party system where two major political parties dominate the government. One of the two parties typically holds a majority in the
legislature and is usually referred to as the majority or governing party while the other is the minority or opposition party. Around the world, the term has
different senses. For example, in the United States, Jamaica, and Malta, the sense of two party system describes an arrangement in which all or nearly all
elected officials belong to one of the only two major parties, and third parties rarely win any seats in the legislature. In such arrangements, two - party
systems are thought to result from various factors like winner takes all election rules. In such systems, while chances for third party candidates winning
election to major national office are remote, it is possible for groups within the larger parties, or in opposition to one or both of them, to exert influence
on the two major parties.
</item 42>

<item 43>
Prime Minister of Pakistan
Prime Minister of the Islamic Republic of Pakistan وزیر اعظم Standard of the Prime Minister of Pakistan Incumbent Nasirul Mulk (caretaker) since 1 June 2018
Style His Excellency (diplomatic) Mr. Prime Minister (informal) Honourable Prime Minister (formal) Member of Cabinet Common Interests Council National Assembly
Reports to President Residence Prime Minister House Seat Islamabad Appointer ECP: by a Convention that is held in the National Assembly, based on appointee's
ability to command confidence among the majority of the members. Term length 5 years. Inaugural holder Liaquat Ali Khan (1947 -- 1951) Formation 14 August 1947;
70 years ago (1947 - 08 - 14) Website www.pmo.gov.pk/
</item 43>

<item 44>
Prime Minister of Pakistan
This position places its holder in leadership of the nation and in control over all matters of internal and foreign policy. The last holder of this position was
Nawaz Sharif who was recently disqualified by the Supreme Court. He was replaced by interim Prime Minister Shahid Khaqan Abbasi. The Prime Minister is elected
by the members of the National Assembly and therefore is usually the leader of the majority party in the parliament. The Constitution of Pakistan vests the
executive powers in the Prime Minister, who is responsible for appointing the Cabinet as well as running the executive branch, taking and authorising executive
decisions, appointments and recommendations that require executive confirmation of the Prime Minister.
</item 44>

<item 45>
Politics of Mexico
The Politics of Mexico take place in a framework of a federal presidential representative democratic republic whose government is based on a congressional
system, whereby the President of Mexico is both head of state and head of government, and of a multi-party system. The federal government represents the United
Mexican States and is divided into three branches: executive, legislative and judicial, as established by the Political Constitution of the United Mexican
States, published in 1917. The constituent states of the federation must also have a republican form of government based on a congressional system as
established by their respective constitutions.
</item 45>

<item 46>
Cabinet of the United States
The heads of the executive departments and all other federal agency heads are nominated by the President and then presented to the Senate for confirmation or
rejection by a simple majority (although before the use of the ``nuclear option ''during the 113th US Congress, they could have been blocked by filibuster,
requiring cloture to be invoked by ​ ⁄ supermajority to further consideration). If approved, they receive their commission scroll, are sworn in and then begin
their duties.
</item 46>

<item 47>
President of Sierra Leone
As the head of the executive branch of the Sierra Leone government, the president implements laws passed by parliament. The president has influence, especially
over members of the party of the President in the legislative branch of Parliament. The president constitutionally appoints judges of the Sierra Leone Judicial
branch, including judges of the high court, the court of appeals and the Supreme Court. The president heads a Cabinet of ministers, which must be approved by
the Parliament. The president is the most famous, the most powerful, and the most influential person in the Government of Sierra Leone. The President of Sierra
Leone is addressed as His Excellency. The current President of Sierra Leone is Rt. Brigadier Julius Maada Bio.
</item 47>

<item 48>
Prime minister
Bahrain's prime minister, Sheikh Khalifah bin Sulman Al Khalifah has been in the post since 1970, making him the longest serving non-elected prime minister.
</item 48>

<item 49>
Political party
with power split between Democrats and Republicans. Still coalition governments struggle, sometimes for years, to change policy and often fail altogether, post
World War II France and Italy being prime examples. When one party in a two-party system controls all elective branches, however, policy changes can be both
swift and significant. Democrats Woodrow Wilson, Franklin Roosevelt and Lyndon Johnson were beneficiaries of such fortuitous circumstances, as were Republicans
as far removed in time as Abraham Lincoln and Ronald Reagan. Barack Obama briefly had such an advantage between 2009 and 2011.
</item 49>

<item 50>
Senate of Pakistan
First convened in 1973, the Senate's composition and powers are established by the Article 59 of the Constitution of Pakistan. Each province of Pakistan are
represented by fourteen senators and eight senators from the tribal areas regardless of population, who serve staggered six-year terms. The Senate secretariat
is located in the east wing of the Parliament Building; the National Assembly convenes in the west wing of the same building.
</item 50>

<item 51>
Mali
Until the military coup of 22 March 2012 and a second military coup in December 2012, Mali was a constitutional democracy governed by the Constitution of 12
January 1992, which was amended in 1999. The constitution provides for a separation of powers among the executive, legislative, and judicial branches of
government. The system of government can be described as "semi-presidential". Executive power is vested in a president, who is elected to a five-year term by
universal suffrage and is limited to two terms.
</item 51>

<item 52>
Eswatini
Nominations take place at the chiefdoms. On the day of nomination, the name of the nominee is raised by a show of hand and the nominee is given an opportunity
to indicate whether he or she accepts the nomination. If he or she accepts it, he or she must be supported by at least ten members of that chiefdom. The
nominations are for the position of Member of Parliament, Constituency Headman (Indvuna) and the Constituency Executive Committee (Bucopho). The minimum number
of nominees is four and the maximum is ten.
</item 52>

<item 53>
List of chief ministers of Punjab (India)
A brief interlude under Surjit Singh Barnala followed, after which three Congress - led governments took office -- led by Beant Singh from 1992 to 1995,
Harcharan Singh Brar from 1995 to 1996 and Rajinder Kaur Bhattal from 1996 to 1997. Upon taking office, Rajinder Kaur Bhattal became the first female chief
minister of Punjab and overall the 8th female chief minister in India.
</item 53>

<item 54>
Term limits in the United States
Office Term limits President Limited to being elected to a total of 2 four - year terms. A President by succession who completes more than two years of a former
President's unfinished term may be elected in his or her own right only once, and 2 more four - year terms are permitted if they complete two years or less.
Becoming a President by succession may happen to someone an unlimited number of times, for example, if he or she is Vice President and the President dies,
resigns or is removed from office via impeachment conviction. Vice President Unlimited four - year terms House of Representatives Unlimited two - year terms
Senate Unlimited six - year terms Supreme Court No term limits, appointed to serve ``during good behavior ''(but can be impeached and removed from office for``
high Crimes and Misdemeanors''); in practice a Justice serves until death or stepping down (by retirement or resignation)
</item 54>

<item 55>
Politics of Japan
Several political parties exist in Japan, however, the politics of Japan have primarily been dominated by the LDP since 1955, with the DPJ playing an important
role as opposition several times. LDP was a ruling party during decades since 1955. Despite of existence of multiple parties, other parties were completely
ignored. Most of the prime ministers were elected from inner factions of LDP.
</item 55>

<item 56>
United States House of Representatives
The presiding officer is the Speaker of the House, who is elected by the members thereof and is therefore traditionally the leader of the controlling party. He
or she and other floor leaders are chosen by the Democratic Caucus or the Republican Conference, depending on whichever party has more voting members. The House
meets in the south wing of the United States Capitol.
</item 56>

<item 57>
2017 United Kingdom general election
The United Kingdom general election of 2017 took place on Thursday 8 June. Each of the 650 constituencies elected one Member of Parliament (MP) to the House of
Commons. Under the Fixed - term Parliaments Act 2011 an election had not been due until 7 May 2020, but a call by Prime Minister Theresa May for a snap election
was ratified by the necessary supermajority in a 522 - 13 vote in the House of Commons on 19 April 2017.
</item 57>

<item 58>
Union territory
The Parliament of India can pass a law to amend the Constitution and provide a Legislature with elected Members and a Chief Minister for a Union Territory, as
it has done for Delhi and Puducherry. In general, The President of India appoints an administrator or lieutenant - governor for each UT. There are seven union
territories, including Chandigarh, the joint capital of Punjab and Haryana.
</item 58>

<item 59>
Federalism
Usually, a federation is formed at two levels: the central government and the regions (states, provinces, territories), and little to nothing is said about
second or third level administrative political entities. Brazil is an exception, because the 1988 Constitution included the municipalities as autonomous
political entities making the federation tripartite, encompassing the Union, the States, and the municipalities. Each state is divided into municipalities
(municípios) with their own legislative council (câmara de vereadores) and a mayor (prefeito), which are partly autonomous from both Federal and State
Government. Each municipality has a "little constitution", called "organic law" (lei orgânica). Mexico is an intermediate case, in that municipalities are
granted full-autonomy by the federal constitution and their existence as autonomous entities (municipio libre, "free municipality") is established by the
federal government and cannot be revoked by the states' constitutions. Moreover, the federal constitution determines which powers and competencies belong
exclusively to the municipalities and not to the constituent states. However, municipalities do not have an elected legislative assembly.
</item 59>

<item 60>
Parliament
In the United Kingdom, Parliament consists of the House of Commons, the House of Lords, and the Monarch. The House of Commons is composed of 650 (soon to be
600) members who are directly elected by British citizens to represent single - member constituencies. The leader of a Party that wins more than half the seats,
or less than half but is able to gain the support of smaller parties to achieve a majority in the house is invited by the Monarch to form a government. The
House of Lords is a body of long - serving, unelected members: Lords Temporal - 92 of whom inherit their titles (and of whom 90 are elected internally by
members of the House to lifetime seats), 588 of whom have been appointed to lifetime seats, and Lords Spiritual - 26 bishops, who are part of the house while
they remain in office.
</item 60>

<item 61>
Separation of powers
The term tripartite system is commonly ascribed to French Enlightenment political philosopher Baron de Montesquieu, although he did not use such a term. In
reality he referred to ``distribution ''of powers. In The Spirit of the Laws (1748), Montesquieu described the various forms of distribution of political power
among a legislature, an executive, and a judiciary. Montesquieu's approach was to present and defend a form of government which was not excessively centralized
in all its powers to a single monarch or similar ruler, form of government known then as`` aristocracy''. He based this model on the Constitution of the Roman
Republic and the British constitutional system. Montesquieu took the view that the Roman Republic had powers separated so that no one could usurp complete
power. In the British constitutional system, Montesquieu discerned a separation of powers among the monarch, Parliament, and the courts of law.
</item 61>

<item 62>
Party leaders of the United States House of Representatives
The style and role of any minority leader is influenced by a variety of elements, including personality and contextual factors, such as the size and cohesion of
the minority party, whether his or her party controls the White House, the general political climate in the House, and the controversy that is sometimes
associated with the legislative agenda. Despite the variability of these factors, there are a number of institutional obligations associated with this position.
Many of these assignments or roles are spelled out in the House rule book. Others have devolved upon the position in other ways. To be sure, the minority leader
is provided with extra staff resources—beyond those accorded him or her as a Representative—to assist in carrying out diverse leadership functions. Worth
emphasis is that there are limits on the institutional role of the minority leader, because the majority party exercises disproportionate influence over the
agenda, partisan ratios on committees, staff resources, administrative operations, and the day-to-day schedule and management of floor activities.
</item 62>

<item 63>
Speaker of the United States House of Representatives
The Speaker of the House is the presiding officer of the United States House of Representatives. The office was established in 1789 by Article I, Section 2 of
the United States Constitution. The Speaker is the political and parliamentary leader of the House of Representatives, and is simultaneously the House's
presiding officer, de facto leader of the body's majority party, and the institution's administrative head. Speakers also perform various other administrative
and procedural functions. Given these several roles and responsibilities, the Speaker usually does not personally preside over debates. That duty is instead
delegated to members of the House from the majority party. Neither does the Speaker regularly participate in floor debates nor vote.
</item 63>

<item 64>
Gujarat Legislative Assembly
Gujarat Legislative Assembly or Gujarat Vidhan Sabha is the unicameral legislature of the Indian state of Gujarat. It is situated in the capital Gandhinagar.
Presently, 182 members of the Legislative Assembly are directly elected from the single - seat constituencies and one member is nominated. It has term of 5
years unless it is dissolved sooner. 13 constituencies are reserved for scheduled castes and 27 constituencies for scheduled tribes.
</item 64>

<item 65>
Governor-General of the Philippines
Governor - General of the Philippines Residence Fort San Pedro (1565 -- 1572) Palacio del Gobernador (1572 -- 1863) Malacañang Palace (1863 -- 1945) Mansion
House (1942 -- 1945) Appointer Viceroy of New Spain Monarch of Spain Monarch of Great Britain President of the United States Emperor of Japan Precursor Various,
the barangay system Formation 27 April 1565 First holder Miguel López de Legazpi (under Spain) Dawsonne Drake (under Great Britain) Wesley Merritt (under the
United States) Masaharu Homma (under Japan) Final holder Diego de los Ríos (under Spain) Dawsonne Drake (under Great Britain) Frank Murphy (under the United
States) Tomoyuki Yamashita (under Japan) Abolished 6 October 1945 Succession President of the Philippines
</item 65>

<item 66>
President's rule
The article was used for the first time in Uttar Pradesh 1954. It was also used in the state of Patiala and East Punjab States Union (PEPSU) and during the
Vimochana Samaram to dismiss the democratically elected Communist state government of Kerala on 31 July 1959. In the 1970s and 1980s, it was common for the
central government to dismiss state governments led by opposition parties. The Indira Gandhi regime and post-emergency Janata Party were noted for this
practice. Indira Gandhi's government between 1966 and 1977 is known to have imposed President's rule 39 times in different states. Similarly, the Janata Party
which came to power after the emergency issued President's rule in 9 states which were ruled by Congress.
</item 66>

<item 67>
Estanislau da Silva
After Timor Leste achieved independence in 2002, Da Silva was appointed as the country's first Minister for Agriculture, Forestry and Fisheries. On 10 July
2006, he was sworn in as the First Deputy Prime Minister of Timor Leste. He was sworn in as the acting Prime Minister on 19 May 2007 to replace José Ramos-Horta
who had been elected President of the young nation. He left office when Xanana Gusmão was sworn in as Prime Minister on 8 August 2007, following the June 2007
parliamentary election.
</item 67>

<item 68>
Frank Forde
Francis Michael Forde (18 July 1890 -- 28 January 1983) was an Australian politician who served as Prime Minister of Australia from 6 to 13 July 1945. He held
office after the death of John Curtin, and is the shortest - serving prime minister in Australia's history.
</item 68>

<item 69>
Prime minister
This contrasts with the presidential system, in which the president (or equivalent) is both the head of state and the head of the government. In some
presidential or semi-presidential systems, such as those of France, Russia or South Korea, the prime minister is an official generally appointed by the
president but usually approved by the legislature and responsible for carrying out the directives of the president and managing the civil service. The head of
government of the People's Republic of China is referred to as the Premier of the State Council and the premier of the Republic of China (Taiwan) is also
appointed by the president, but requires no approval by the legislature.
</item 69>

<item 70>
Political party
The UK political system, while technically a multi-party system, has functioned generally as a two-party (sometimes called a "two-and-a-half party") system;
since the 1920s the two largest political parties have been the Conservative Party and the Labour Party. Before the Labour Party rose in British politics the
Liberal Party was the other major political party along with the Conservatives. Though coalition and minority governments have been an occasional feature of
parliamentary politics, the first-past-the-post electoral system used for general elections tends to maintain the dominance of these two parties, though each
has in the past century relied upon a third party to deliver a working majority in Parliament. (A plurality voting system usually leads to a two-party system, a
relationship described by Maurice Duverger and known as Duverger's Law.) There are also numerous other parties that hold or have held a number of seats in
Parliament.
</item 70>

<item 71>
Auckland
In October 2010, Manukau City mayor Len Brown was elected mayor of the amalgamated Auckland Council. He was re-elected for a second term in October 2013. Brown
did not stand for re-election in the 2016 mayoral election, and was succeeded by successful candidate Phil Goff in October 2016. Twenty councillors make up the
remainder of the Auckland Council governing body, elected from thirteen electoral wards.
</item 71>

<item 72>
President of Mexico
The presidential term was set at four years from 1821 to 1934, and has been set at six years since 1934. The president is elected by direct, popular, universal
suffrage. Whoever wins a simple plurality of the national vote is elected; there is no runoff election.
</item 72>

<item 73>
Tawfik Abu Al-Huda
Tawfik Abu al-Huda () (also known as Tawfik Pasha Abul-Huda) (1894 – 1 July 1956) served several terms as Prime Minister of Jordan. First he served as Prime
minister of Transjordan from September 28, 1938 to October 15, 1944, and he served another term from December 28, 1947 to April 12, 1950. Between July 25, 1951
and May 5, 1953 and from May 4, 1954 to May 30, 1955 he served as Prime Minister of Jordan. During his last term as Prime Minister, he tried to consolidate the
power of King Hussein by holding parliamentary elections which many accused of being fraudulent.
</item 73>

<item 74>
House of Commons of Canada
House of Commons of Canada Chambre des communes du Canada 42nd Parliament Type Type Lower House of the Parliament of Canada Leadership Speaker Geoff Regan,
Liberal Since December 3, 2015 Prime Minister Justin Trudeau, Liberal Since November 4, 2015 Leader of the Official Opposition Andrew Scheer, Conservative Since
May 27, 2017 Leader of the Government in the House of Commons Bardish Chagger, Liberal Since August 19, 2016 Opposition House Leader Candice Bergen,
Conservative Since September 15, 2016 Structure Seats 338 Political groups HM Government Liberal Party (183) HM Loyal Opposition Conservative Party (97) Other
Parties New Democratic Party (44) Bloc Québécois (10) Green Party (1) Independent (2) Vacant (1) Salary C $172,700 (sessional indemnity effective April 1, 2017)
Elections Voting system First - past - the - post Last election October 19, 2015 Next election Scheduled for October 21, 2019 Meeting place Centre Block --
Parliament Hill Ottawa Website www.ourcommons.ca
</item 74>

<item 75>
List of chief ministers of Delhi
The Chief Minister of Delhi is the chief executive of the National Capital Territory of Delhi in north India. According to the Constitution of India, the
lieutenant governor is Delhi's de jure head, but de facto executive authority rests with its chief minister. Following elections to the Delhi Legislative
Assembly, the lieutenant governor usually invites the party with a majority of seats to form the government. The President of India, on the advice of the
lieutenant governor, appoints the chief minister, whose council of ministers are collectively responsible to the assembly. Given that he has the confidence of
the assembly, the chief minister's term is for five years and is subject to no term limits.
</item 75>

<item 76>
Speaker of the New Zealand House of Representatives
In New Zealand, the Speaker of the House of Representatives (Māori: Te Mana Whakawā o te Whare) is the individual who chairs the country's legislative body, the
New Zealand House of Representatives. The individual who holds the position is elected by members of the House from among their number in the first session
after each general election. The current Speaker is Trevor Mallard, who was initially elected on 7 November 2017.
</item 76>

<item 77>
Party leaders of the United States House of Representatives
Starting with Republican Nicholas Longworth in 1925, and continued through the Democrats' control of the House from 1931 to 1995, save for Republican majorities
in 1947–49 and 1953–55, all majority leaders have directly ascended to the Speakership brought upon by the retirement of the incumbent. The only exceptions
during this period were Charles A. Halleck who became Republican House leader and Minority Leader from 1959 to 1965, Hale Boggs who died in a plane crash, and
Dick Gephardt who became the Democrats' House leader but as Minority Leader since his party lost control in the 1994 midterm elections. Since 1995, the only
Majority Leader to become Speaker is John Boehner, though indirectly as his party lost control in the 2006 midterms elections. He subsequently served as
Republican House leader and Minority Leader from 2007 to 2011 and then was elected Speaker when the House reconvened in 2011.
</item 77>

<item 78>
Elections in the United States
The United States has a presidential system of government, which means that the executive and legislature are elected separately. Article One of the United
States Constitution requires that any election for the U.S. President must occur on a single day throughout the country; elections for Congressional offices,
however, can be held at different times. Congressional and presidential elections take place simultaneously every four years, and the intervening Congressional
elections, which take place every two years, are called Midterm elections.
</item 78>

<item 79>
Term of office
In the United States, the president of the United States is elected indirectly through the United States Electoral College to a four - year term, with a term
limit of two terms (totaling eight years) or a maximum of ten years if the president acted as president for two years or less in a term where another was
elected as president, imposed by the Twenty - second Amendment to the United States Constitution, ratified in 1951.
</item 79>

<item 80>
Tony Blair
Anthony Charles Lynton Blair (born 6 May 1953) is a British politician who served as Prime Minister of the United Kingdom from 1997 to 2007 and Leader of the
Labour Party from 1994 to 2007. He is the most recent British Labour Party leader to have won a general election.
</item 80>

<item 81>
Two-party system
In contrast, in the United Kingdom and Australia and in other parliamentary systems and elsewhere, the term two - party system is sometimes used to indicate an
arrangement in which two major parties dominate elections but in which there are viable third parties which do win seats in the legislature, and in which the
two major parties exert proportionately greater influence than their percentage of votes would suggest.
</item 81>

<item 82>
Party leaders of the United States Senate
The Constitution designates the Vice President of the United States as President of the United States Senate. The Constitution also calls for a President pro
tempore to serve as the leader of the body when the President of the Senate (the Vice President) is absent. In practice, neither the Vice President nor the
President pro tempore -- customarily the most senior (longest - serving) Senator in the majority party -- actually presides over the Senate on a daily basis;
that task is given to junior Senators of the majority party. Since the Vice President may be of a different party than the majority and is not a member subject
to discipline, the rules of procedure of the Senate give the presiding officer very little power and none beyond the presiding role. For these reasons, it is
the Majority Leader who, in practice, manages the Senate. This is in contrast to the House of Representatives where the elected Speaker of the House has a great
deal of discretionary power and generally presides over votes on bills.
</item 82>

<item 83>
Party leaders of the United States House of Representatives
The current Minority Leader Nancy Pelosi, of the United States House of Representatives serves as floor leader of the opposition party, and is the counterpart
to the Majority Leader. Unlike the Majority Leader, the Minority Leader is on the ballot for Speaker of the House during the convening of the Congress. If the
Minority Leader's party takes control of the House, and the party officers are all re-elected to their seats, the Minority Leader is usually the party's top
choice for Speaker for the next Congress, while the Minority Whip is typically in line to become Majority Leader. The Minority Leader usually meets with the
Majority Leader and the Speaker to discuss agreements on controversial issues.
</item 83>

<item 84>
Governor of the Bank of England
The 120th and current Governor is the Canadian Mark Carney, appointed in 2013. He is the first non-Briton to be appointed to the post, but made a commitment to
the Prime Minister to take up British citizenship.
</item 84>

<item 85>
European Union law
[citation needed] Since Ireland refused to consent to changes in the Treaty of Lisbon 2007, there remains one Commissioner for each of the 28 member states,
including the President and the High Representative for Foreign and Security Policy (currently Federica Mogherini). The Commissioners (and most importantly, the
portfolios they will hold) are bargained over intensively by the member states. The Commissioners, as a block, are then subject to a qualified majority vote of
the Council to approve, and majority approval of the Parliament. The proposal to make the Commissioners be drawn from the elected Parliament, was not adopted in
the Treaty of Lisbon. This means Commissioners are, through the appointment process, the unelected subordinates of member state governments.
</item 85>

<item 86>
Scottish Parliament
Parliamentary time is also set aside for question periods in the debating chamber. A "General Question Time" takes place on a Thursday between 11:40 a.m. and 12
p.m. where members can direct questions to any member of the Scottish Government. At 2.30pm, a 40-minute long themed "Question Time" takes place, where members
can ask questions of ministers in departments that are selected for questioning that sitting day, such as health and justice or education and transport. Between
12 p.m. and 12:30 p.m. on Thursdays, when Parliament is sitting, First Minister's Question Time takes place. This gives members an opportunity to question the
First Minister directly on issues under their jurisdiction. Opposition leaders ask a general question of the First Minister and then supplementary questions.
Such a practice enables a "lead-in" to the questioner, who then uses their supplementary question to ask the First Minister any issue. The four general
questions available to opposition leaders are:
</item 86>

<item 87>
Monarchy of the United Kingdom
In 1714, Queen Anne was succeeded by her second cousin, and Sophia's son, George I, Elector of Hanover, who consolidated his position by defeating Jacobite
rebellions in 1715 and 1719. The new monarch was less active in government than many of his British predecessors, but retained control over his German kingdoms,
with which Britain was now in personal union. Power shifted towards George's ministers, especially to Sir Robert Walpole, who is often considered the first
British prime minister, although the title was not then in use. The next monarch, George II, witnessed the final end of the Jacobite threat in 1746, when the
Catholic Stuarts were completely defeated. During the long reign of his grandson, George III, Britain's American colonies were lost, the former colonies having
formed the United States of America, but British influence elsewhere in the world continued to grow, and the United Kingdom of Great Britain and Ireland was
created by the Acts of Union 1800.
</item 87>

<item 88>
Tucson, Arizona
Both the council members and the mayor serve four-year terms; none face term limits. Council members are nominated by their wards via a ward-level primary held
in September. The top vote-earners from each party then compete at-large for their ward's seat on the November ballot. In other words, on election day the whole
city votes on all the council races up for that year. Council elections are severed: Wards 1, 2, and 4 (as well as the mayor) are up for election in the same
year (most recently 2011), while Wards 3, 5, and 6 share another year (most recently 2013).
</item 88>

<item 89>
Primus inter pares
Primus inter pares (Ancient Greek: Πρῶτος μεταξὺ ἴσων, prōtos metaxỳ ísōn) is a Latin phrase meaning first among equals. It is typically used as an honorary
title for those who are formally equal to other members of their group but are accorded unofficial respect, traditionally owing to their seniority in office.
Historically, the princeps senatus of the Roman Senate was such a figure and initially bore only the distinction that he was allowed to speak first during
debate. Also, Constantine the Great was given the role of primus inter pares. However, the term is also often used ironically or self - deprecatingly by leaders
with much higher status as a form of respect, camaraderie, or propaganda. After the fall of the Republic, Roman emperors initially referred to themselves only
as princeps despite having power of life and death over their ``fellow citizens ''.
</item 89>

<item 90>
Minister of State
Germany: Minister of State (Staatsminister in German) is the title given to a parliamentary state secretary (a member of parliament serving as a political aide
to a cabinet minister) serving in the Foreign Office or the Chancellor's Office. Accordingly, Minister of State ranks between a Secretary of State and a Federal
Minister. It is also used as the title of cabinet ministers of certain German states. Historically, the same title was used (sometimes alternating with other
styles), notably as head of government in certain of the many constituent monarchies of pre-reunion Germany, e.g. in Hesse - Darmstadt, Hesse - Kassel (or Hesse
- Cassel), Lippe, Schaumburg - Lippe, in Hannover, Mecklenburg - Strelitz, Reuss - Schleiz - Gera and Reuss Junior Line, electorate / kingdom Saxony, Saxe -
Altenburg, Saxe - Coburg - Gotha, Saxe - Meiningen, Saxe - Weimar - Eisenach, Schwarzburg - Rudolstadt and Schwarzburg - Sondershausen.
</item 90>

<item 91>
First Rutte cabinet
The First Rutte cabinet, also called the Rutte–Verhagen cabinet was the cabinet of the Netherlands from 14 October 2010 until 5 November 2012. The cabinet was
formed by the political parties People's Party for Freedom and Democracy (VVD) and the Christian Democratic Appeal (CDA) after the election of 2010. The
right-wing cabinet was a minority government in the House of Representatives but was supported by the Party for Freedom (PVV) for a majority. It was the first
of three cabinets of Mark Rutte, the Leader of the People's Party for Freedom and Democracy as Prime Minister, with Maxime Verhagen the Leader of the Christian
Democratic Appeal serving as Deputy Prime Minister.
</item 91>

<item 92>
Hung parliament
This was the idea of the Deputy Prime Minister Nick Clegg, then the leader of the Liberal Democrats, who said that this would stop the Prime Minister and leader
of the Conservative Party, David Cameron, from calling a snap election to end the hung parliament, as many other Conservatives had requested.
</item 92>

<item 93>
Erna Solberg
Erna Solberg (; born 24 February 1961) is a Norwegian politician serving as Prime Minister of Norway since 2013 and Leader of the Conservative Party since May
2004.
</item 93>

<item 94>
Hung parliament
Since the elections of 1929, there have been three general elections that resulted in hung parliaments in the UK.  The first was the election in February 1974,
and the ensuing parliament lasted only until October. The second was the May 2010 election, the result of which was a hung parliament with the Conservative
party as the largest single party. The results for the 3 main parties were: Conservatives 306, Labour 258, Liberal Democrats 57. The third one resulted from the
snap election held in June 2017 that had been called for by Theresa May in order to strengthen her majority heading into Brexit negotiations later in 2017.
However, this election backfired on May and her Conservative Party, resulting in a hung parliament after the snap election.The formation of the coalition
resulting from the 2010 election led to the Fixed-term Parliaments Act 2011, which instituted fixed five-year Parliaments and transferred the power to call
early elections from the Prime Minister to Parliament itself.
</item 94>

<item 95>
Queen Victoria
In 1839, Melbourne resigned after Radicals and Tories (both of whom Victoria detested) voted against a bill to suspend the constitution of Jamaica. The bill
removed political power from plantation owners who were resisting measures associated with the abolition of slavery. The Queen commissioned a Tory, Sir Robert
Peel, to form a new ministry. At the time, it was customary for the prime minister to appoint members of the Royal Household, who were usually his political
allies and their spouses. Many of the Queen's ladies of the bedchamber were wives of Whigs, and Peel expected to replace them with wives of Tories. In what
became known as the bedchamber crisis, Victoria, advised by Melbourne, objected to their removal. Peel refused to govern under the restrictions imposed by the
Queen, and consequently resigned his commission, allowing Melbourne to return to office.
</item 95>

<item 96>
Governor of Texas
The state's first constitution in 1845 established the office of governor, to serve for two years, but no more than four years out of every six (essentially a
limit of no more than two consecutive terms). The 1861 secessionist constitution set the term start date at the first Monday in the November following the
election. The 1866 constitution, adopted just after the American Civil War, increased terms to 4 years, but no more than 8 years out of every 12, and moved the
start date to the first Thursday after the organization of the legislature, or ``as soon thereafter as practicable ''. The Reconstruction constitution of 1869
removed the limit on terms, Texas remains one of 14 states with no gubernatorial term limit. The present constitution of 1876 shortened terms back to two years,
but a 1972 amendment increased it again to four years.
</item 96>

<item 97>
Prime Minister of New Zealand
The Prime Minister of New Zealand (Māori: Te Pirimia o Aotearoa) is the head of government of New Zealand. The incumbent Prime Minister, Jacinda Ardern, leader
of the New Zealand Labour Party, took office on 26 October 2017.
</item 97>

<item 98>
List of chief ministers of Punjab (India)
The first chief minister of the newly re-configured state was Giani Gurmukh Singh Musafir who led a Congress government from the Vidhan Parishad, one of only
two to have done so. In the 1967 elections, he was voted out of power in favour of the Akali Das Sant Fateh Singh Group whose leader Gurnam Singh became the
first non-Congress chief minister. Gurnam Singh's government was succeeded by three short - lived Akali Dal governments -- Lachhman Singh Gill's government for
less than a year and for a little more than a year under the returning Gurnam Singh and Parkash Singh Badal. After 272 days under President's rule, the Congress
party returned to power under future President Zail Singh. In 1977, Parkash Singh Badal became the chief minister for the second time. Darbara Singh became
chief minister in 1980 and remained in office for three years before a long period under President's rule.
</item 98>

<item 99>
David Bjornson
David Bjornson (born 7 July 1947 in Selkirk, Manitoba) was a member of the House of Commons of Canada from 1988 to 1993, serving in the 34th Canadian Parliament
for the Progressive Conservative party in the Selkirk riding. By career, he is an electrician.
</item 99>

<item 100>
Giuseppe Pella
Giuseppe Pella (18 April 1902 – 31 May 1981) was an Italian Christian Democratic politician who served as the 31st Prime Minister of Italy from 1953 to 1954. He
was also President of the European Parliament from 1954 to 1956 after the death of Alcide De Gasperi. His economic and monetary policies in the ministry of
finance based Italian reconstruction solidly on the best liberal traditions of Western capitalism.
</item 100>
=== END ITEM id=d5a02059de717a8e ===
