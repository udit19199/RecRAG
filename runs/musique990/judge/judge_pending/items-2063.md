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

=== ITEM id=66c523f9aae92b4e ===
Gold sentences and facts:
Sentence 0: Presbyterian denominations that trace their heritage to the British Isles usually organise their church services inspired by the principles in the Directory of Public Worship, developed by the Westminster Assembly in the 1640s. This directory documented Reformed worship practices and theology adopted and developed over the preceding century by British Puritans, initially guided by John Calvin and John Knox. It was enacted as law by the Scottish Parliament, and became one of the foundational documents of Presbyterian church legislation elsewhere.
  Fact 0.0: Presbyterian denominations that trace their heritage to the British Isles usually organise their church services inspired by the principles in the Directory of Public Worship.
  Fact 0.1: The Directory of Public Worship was developed by the Westminster Assembly in the 1640s.
  Fact 0.2: The Directory of Public Worship documented Reformed worship practices and theology adopted and developed over the preceding century by British Puritans.
  Fact 0.3: The Reformed worship practices were initially guided by John Calvin and John Knox.
  Fact 0.4: The Directory of Public Worship was enacted as law by the Scottish Parliament.
  Fact 0.5: The Directory of Public Worship became one of the foundational documents of Presbyterian church legislation elsewhere.
Sentence 1: The debating chamber of the Scottish Parliament has seating arranged in a hemicycle, which reflects the desire to encourage consensus amongst elected members. There are 131 seats in the debating chamber. Of the total 131 seats, 129 are occupied by the Parliament's elected MSPs and 2 are seats for the Scottish Law Officers – the Lord Advocate and the Solicitor General for Scotland, who are not elected members of the Parliament but are members of the Scottish Government. As such the Law Officers may attend and speak in the plenary meetings of the Parliament but, as they are not elected MSPs, cannot vote. Members are able to sit anywhere in the debating chamber, but typically sit in their party groupings. The First Minister, Scottish cabinet ministers and Law officers sit in the front row, in the middle section of the chamber. The largest party in the Parliament sits in the middle of the semicircle, with opposing parties on either side. The Presiding Officer, parliamentary clerks and officials sit opposite members at the front of the debating chamber.
  Fact 1.0: The debating chamber of the Scottish Parliament has seating arranged in a hemicycle.
  Fact 1.1: The hemicycle seating reflects the desire to encourage consensus amongst elected members.
  Fact 1.2: There are 131 seats in the debating chamber.
  Fact 1.3: 129 of the 131 seats are occupied by the Parliament's elected MSPs.
  Fact 1.4: 2 of the 131 seats are for the Scottish Law Officers.
  Fact 1.5: The Scottish Law Officers are the Lord Advocate and the Solicitor General for Scotland.
  Fact 1.6: The Scottish Law Officers are not elected members of the Parliament.
  Fact 1.7: The Scottish Law Officers are members of the Scottish Government.
  Fact 1.8: The Scottish Law Officers may attend and speak in the plenary meetings of the Parliament.
  Fact 1.9: The Scottish Law Officers cannot vote.
  Fact 1.10: Members are able to sit anywhere in the debating chamber, but typically sit in their party groupings.
  Fact 1.11: The First Minister, Scottish cabinet ministers and Law Officers sit in the front row, in the middle section of the chamber.
  Fact 1.12: The largest party in the Parliament sits in the middle of the semicircle.
  Fact 1.13: Opposing parties sit on either side of the largest party in the semicircle.
  Fact 1.14: The Presiding Officer, parliamentary clerks and officials sit opposite members at the front of the debating chamber.

Retrieved items:
<item 1>
Plymouth
58.1% of the population described themselves in the 2011 census return as being at least nominally Christian and 0.8% as Muslim with all other religions
represented by less than 0.5% each. The portion of people without a religion is 32.9%; above the national average of 24.7%. 7.1% did not state their religious
belief. Since the 2001 Census, the number of Christians and Jews has decreased (-16% and -7% respectively), while all other religions have increased and
non-religious people have almost doubled in number.
</item 1>

<item 2>
Reformed Political Party
The Reformed Political Party (, SGP) is an orthodox Calvinist political party in the Netherlands. The term "Reformed" is not a reference to political reform but
is a synonym for Calvinism—a major branch of Protestantism. The SGP is the oldest political party in the Netherlands in its current form, and has for its entire
existence been in opposition. The party has, owing to its orthodox political ideals and its traditional role in the opposition, been called a testimonial party.
Since the general election of 2017, it has held 3 of the 150 seats of the House of Representatives.
</item 2>

<item 3>
Georgia General Assembly
The Georgia General Assembly began as a unicameral body in 1777 but changed to a bicameral legislature in 1789. It is now made up of a Senate (the upper house)
and a House of Representatives (the lower house). The Senate has 56 members while the House of Representatives has 180. Members from each body serve for two
years, but have no limit to the number of times they can be re-elected. Both senators and representatives are elected from their constituents' districts.
</item 3>

<item 4>
Speaker of the New Zealand House of Representatives
In New Zealand, the Speaker of the House of Representatives (Māori: Te Mana Whakawā o te Whare) is the individual who chairs the country's legislative body, the
New Zealand House of Representatives. The individual who holds the position is elected by members of the House from among their number in the first session
after each general election. The current Speaker is Trevor Mallard, who was initially elected on 7 November 2017.
</item 4>

<item 5>
Marshall Islands
Major religious groups in the Republic of the Marshall Islands include the United Church of Christ (formerly Congregational), with 51.5% of the population; the
Assemblies of God, 24.2%; the Roman Catholic Church, 8.4%; and The Church of Jesus Christ of Latter-day Saints (Mormons), 8.3%; Also represented are Bukot Nan
Jesus (also known as Assembly of God Part Two), 2.2%; Baptist, 1.0%; Seventh-day Adventists, 0.9%; Full Gospel, 0.7%; and the Baha'i Faith, 0.6%; Persons
without any religious affiliation account for a very small percentage of the population. There is also a small community of Ahmadiyya Muslims based in Majuro,
with the first mosque opening in the capital in September 2012.
</item 5>

<item 6>
Dutch Republic
In the Union of Utrecht of 20 January 1579, Holland and Zeeland were granted the right to accept only one religion (in practice, Calvinism). Every other
province had the freedom to regulate the religious question as it wished, although the Union stated every person should be free in the choice of personal
religion and that no person should be prosecuted based on religious choice. William of Orange had been a strong supporter of public and personal freedom of
religion and hoped to unite Protestants and Catholics in the new union, and, for him, the Union was a defeat. In practice, Catholic services in all provinces
were quickly forbidden, and the Reformed Church became the "public" or "privileged" church in the Republic.
</item 6>

<item 7>
Greece
According to the Constitution, executive power is exercised by the President of the Republic and the Government. From the Constitutional amendment of 1986 the
President's duties were curtailed to a significant extent, and they are now largely ceremonial; most political power thus lies in the hands of the Prime
Minister. The position of Prime Minister, Greece's head of government, belongs to the current leader of the political party that can obtain a vote of confidence
by the Parliament. The President of the Republic formally appoints the Prime Minister and, on his recommendation, appoints and dismisses the other members of
the Cabinet.
</item 7>

<item 8>
Estonia
The Prime Minister has the right to appoint a maximum of three such ministers, as the limit of ministers in one government is fifteen. It is also known as the
cabinet. The cabinet carries out the country's domestic and foreign policy, shaped by parliament; it directs and co-ordinates the work of government
institutions and bears full responsibility for everything occurring within the authority of executive power. The government, headed by the Prime Minister, thus
represents the political leadership of the country and makes decisions in the name of the whole executive power.
</item 8>

<item 9>
United Nations General Assembly
All 193 members states of the United Nations are members of the General Assembly. Further, the United Nations General Assembly may grant observer status to an
international organization, entity or non-member state, which entitles the entity to participate in the work of the United Nations General Assembly, though with
limitations.
</item 9>

<item 10>
Scottish Parliament
Several procedures enable the Scottish Parliament to scrutinise the Government. The First Minister or members of the cabinet can deliver statements to
Parliament upon which MSPs are invited to question. For example, at the beginning of each parliamentary year, the First Minister delivers a statement to the
chamber setting out the Government's legislative programme for the forthcoming year. After the statement has been delivered, the leaders of the opposition
parties and other MSPs question the First Minister on issues related to the substance of the statement.
</item 10>

<item 11>
Jehovah's Witnesses
As of August 2015, Jehovah's Witnesses report an average of 8.2 million publishers—the term they use for members actively involved in preaching—in 118,016
congregations. In 2015, these reports indicated over 1.93 billion hours spent in preaching and "Bible study" activity. Since the mid-1990s, the number of peak
publishers has increased from 4.5 million to 8.2 million. In the same year, they conducted "Bible studies" with over 9.7 million individuals, including those
conducted by Witness parents with their children. Jehovah's Witnesses estimate their current worldwide growth rate to be 1.5% per year.
</item 11>

<item 12>
Democratic Party of Oregon
The Democratic Party of Oregon, based in Portland, is the official Oregon affiliate of the United States Democratic Party. It is recognized by the state of
Oregon as a major political party, along with the Oregon Republican Party. The State Central Committee, made up of two delegates elected from each of Oregon's
36 counties and one additional delegate for every 15,000 registered Democrats, is the main authoritative body of the party. After Oregon was admitted into the
Union in 1859, the Democratic party controlled the state. Oregon elected twice as many Democrats as Republicans between 1859 and 1879 in statewide elections for
governor, secretary of state, state treasurer, and congressmen. The party holds 38 members in the State House that has 60 representatives total, and 18 members
in the State Senate, out of 30 delegates total. The party also holds the Governor's office (Kate Brown), Attorney General (Ellen Rosenblum), Labor Commissioner
(Val Hoyle), and State Treasurer (Tobias Read). The Democrats also have both U.S senate positions in their state and send four of the five U.S House
representatives from Oregon to D.C.
</item 12>

<item 13>
European Union law
[citation needed] Since Ireland refused to consent to changes in the Treaty of Lisbon 2007, there remains one Commissioner for each of the 28 member states,
including the President and the High Representative for Foreign and Security Policy (currently Federica Mogherini). The Commissioners (and most importantly, the
portfolios they will hold) are bargained over intensively by the member states. The Commissioners, as a block, are then subject to a qualified majority vote of
the Council to approve, and majority approval of the Parliament. The proposal to make the Commissioners be drawn from the elected Parliament, was not adopted in
the Treaty of Lisbon. This means Commissioners are, through the appointment process, the unelected subordinates of member state governments.
</item 13>

<item 14>
Galashiels Baptist Church
Galashiels Baptist Church is located in the town of Galashiels, in the heart of the Scottish Borders. It was founded in 1804 and is affiliated to the Baptist
Union of Scotland.
</item 14>

<item 15>
Dutch Republic
During the Republic, any person who wished to hold public office had to conform to the Reformed Church and take an oath to this effect. The extent to which
different religions or denominations were persecuted depended much on the time period and regional or city leaders. In the beginning, this was especially
focused on Roman Catholics, being the religion of the enemy. In 17th-century Leiden, for instance, people opening their homes to services could be fined 200
guilders (a year's wage for a skilled tradesman) and banned from the city. Throughout this, however, personal freedom of religion existed and was one factor –
along with economic reasons – in causing large immigration of religious refugees from other parts of Europe.
</item 15>

<item 16>
Protestantism
As the Reformers wanted all members of the church to be able to read the Bible, education on all levels got a strong boost. By the middle of the eighteenth
century, the literacy rate in England was about 60 per cent, in Scotland 65 per cent, and in Sweden eight of ten men and women were able to read and to write.
Colleges and universities were founded. For example, the Puritans who established Massachusetts Bay Colony in 1628 founded Harvard College only eight years
later. About a dozen other colleges followed in the 18th century, including Yale (1701). Pennsylvania also became a centre of learning.
</item 16>

<item 17>
Scottish Parliament
The election produced a majority SNP government, making this the first time in the Scottish Parliament where a party has commanded a parliamentary majority. The
SNP took 16 seats from Labour, with many of their key figures not returned to parliament, although Labour leader Iain Gray retained East Lothian by 151 votes.
The SNP took a further eight seats from the Liberal Democrats and one seat from the Conservatives. The SNP overall majority meant that there was sufficient
support in the Scottish Parliament to hold a referendum on Scottish independence.
</item 17>

<item 18>
Andy Kerr (Scottish politician)
Andy Kerr (born 17 March 1962, East Kilbride, South Lanarkshire) is a Scottish Labour politician and former Member of the Scottish Parliament for East Kilbride
constituency, a seat which he held from 1999 until 2011.
</item 18>

<item 19>
European Union law
Although the European Union does not have a codified constitution, like every political body it has laws which "constitute" its basic governance structure. The
EU's primary constitutional sources are the Treaty on European Union (TEU) and the Treaty on the Functioning of the European Union (TFEU), which have been
agreed or adhered to among the governments of all 28 member states. The Treaties establish the EU's institutions, list their powers and responsibilities, and
explain the areas in which the EU can legislate with Directives or Regulations. The European Commission has the initiative to propose legislation. During the
ordinary legislative procedure, the Council (which are ministers from member state governments) and the European Parliament (elected by citizens) can make
amendments and must give their consent for laws to pass. The Commission oversees departments and various agencies that execute or enforce EU law. The "European
Council" (rather than the Council, made up of different government Ministers) is composed of the Prime Ministers or executive Presidents of the member states.
It appoints the Commissioners and the board of the European Central Bank.
</item 19>

<item 20>
Presbyterianism
Presbyterianism is a part of the Reformed tradition within Protestantism which traces its origins to the British Isles. Presbyterian churches derive their name
from the presbyterian form of church government, which is governed by representative assemblies of elders. Many Reformed churches are organized this way, but
the word "Presbyterian," when capitalized, is often applied uniquely to the churches that trace their roots to the Scottish and English churches that bore that
name and English political groups that formed during the English Civil War. Presbyterian theology typically emphasizes the sovereignty of God, the authority of
the Scriptures, and the necessity of grace through faith in Christ. Presbyterian church government was ensured in Scotland by the Acts of Union in 1707 which
created the kingdom of Great Britain. In fact, most Presbyterians found in England can trace a Scottish connection, and the Presbyterian denomination was also
taken to North America mostly by Scots and Scots-Irish immigrants. The Presbyterian denominations in Scotland hold to the theology of John Calvin and his
immediate successors, although there are a range of theological views within contemporary Presbyterianism.
</item 20>

<item 21>
House of Commons of Canada
House of Commons of Canada Chambre des communes du Canada 42nd Parliament Type Type Lower House of the Parliament of Canada Leadership Speaker Geoff Regan,
Liberal Since December 3, 2015 Prime Minister Justin Trudeau, Liberal Since November 4, 2015 Leader of the Official Opposition Andrew Scheer, Conservative Since
May 27, 2017 Leader of the Government in the House of Commons Bardish Chagger, Liberal Since August 19, 2016 Opposition House Leader Candice Bergen,
Conservative Since September 15, 2016 Structure Seats 338 Political groups HM Government Liberal Party (183) HM Loyal Opposition Conservative Party (97) Other
Parties New Democratic Party (44) Bloc Québécois (10) Green Party (1) Independent (2) Vacant (1) Salary C $172,700 (sessional indemnity effective April 1, 2017)
Elections Voting system First - past - the - post Last election October 19, 2015 Next election Scheduled for October 21, 2019 Meeting place Centre Block --
Parliament Hill Ottawa Website www.ourcommons.ca
</item 21>

<item 22>
Canadian Armed Forces
The Armed Forces' 115,349 personnel are divided into a hierarchy of numerous ranks of officers and non-commissioned members. The governor general appoints, on
the advice of the prime minister, the Chief of the Defence Staff (CDS) as the highest ranking commissioned officer in the Armed Forces and who, as head of the
Armed Forces Council, is in command of the Canadian Forces. The Armed Forces Council generally operates from National Defence Headquarters (NDHQ) in Ottawa,
Ontario. On the Armed Forces Council sit the heads of Canadian Joint Operations Command and Canadian Special Operations Forces Command, the Vice Chief of the
Defence Staff, and the heads of the Royal Canadian Navy, the Canadian Army, the Royal Canadian Air Force and other key Level 1 organizations. The sovereign and
most other members of the Canadian Royal Family also act as colonels-in-chief, honorary air commodores, air commodores-in-chief, admirals, and captains-general
of Canadian Forces units, though these positions are ceremonial.
</item 22>

<item 23>
David Bowden
Bowden was born in England, educated at Newcastle Boys' High School and ordained in 1960. He began his ordained ministry with curacies in Armidale and West
Tamworth. He was the incumbent at Warialda, Savona (New York, United States), Berkeley (California), Glen Innes and Terrigal. He was Archdeacon of the Central
Coast from 1985 to 1992; and of Newcastle until his ordination to the episcopate.
</item 23>

<item 24>
Glorious Revolution
The Revolution permanently ended any chance of Catholicism becoming re-established in England. For British Catholics its effects were disastrous both socially
and politically: Catholics were denied the right to vote and sit in the Westminster Parliament for over a century; they were also denied commissions in the
army, and the monarch was forbidden to be Catholic or to marry a Catholic, this latter prohibition remaining in force until 2015. The Revolution led to limited
tolerance for Nonconformist Protestants, although it would be some time before they had full political rights. It has been argued, mainly by Whig historians,
that James's overthrow began modern English parliamentary democracy: the Bill of Rights 1689 has become one of the most important documents in the political
history of Britain and never since has the monarch held absolute power.
</item 24>

<item 25>
Margaret Tudor
Margaret Tudor (28 November 1489 – 18 October 1541) was Queen of Scots from 1503 until 1513 by marriage to James IV of Scotland and then, after her husband died
fighting the English, she became regent for their son James V of Scotland from 1513 until 1515. She was born at Westminster Palace as the eldest daughter of
King Henry VII of England and Elizabeth of York, and granddaughter of Margaret Beaufort, Edward IV of England and Queen Elizabeth Woodville. Margaret Tudor had
several pregnancies, but most of her children died young or were stillborn. As queen dowager she married Archibald Douglas, 6th Earl of Angus. Through her first
and second marriages, respectively, Margaret was the grandmother of both Mary, Queen of Scots, and Mary's second husband, Lord Darnley. Margaret's marriage in
1503 to James IV linked the royal houses of England and Scotland, which a century later resulted in the Union of the Crowns. Upon his ascent to the English
throne, Margaret's great-grandson, James VI and I, was the first person to be monarch of both Scotland and England.
</item 25>

<item 26>
Primus inter pares
Various modern figures such as the Chair of the Federal Reserve, the prime minister of parliamentary regimes, the Federal President of Switzerland, the Chief
Justice of the United States, the Archbishop of Canterbury of the Anglican Communion and the Ecumenical Patriarch of the Eastern Orthodox Church fall under both
senses: bearing higher status and various additional powers while remaining still merely equal to their peers in important senses.
</item 26>

<item 27>
Margaret Knox
Margaret Knox (née Stewart; 1547 – after 1612) was a Scottish noblewoman and the second wife of Scottish reformer John Knox, whom she married when she was 17
years old and he 54. The marriage caused consternation from Mary, Queen of Scots, as the couple had married without having obtained royal consent.
</item 27>

<item 28>
United States House of Representatives
The composition of the House is established by Article One of the United States Constitution. The House is composed of Representatives who sit in congressional
districts that are allocated to each of the 50 states on a basis of population as measured by the U.S. Census, with each district entitled to one
representative. Since its inception in 1789, all Representatives have been directly elected. The total number of voting representatives is fixed by law at 435.
As of the 2010 Census, the largest delegation is that of California, with fifty - three representatives. Seven states have the smallest delegation possible, a
single representative: Alaska, Delaware, Montana, North Dakota, South Dakota, Vermont, and Wyoming.
</item 28>

<item 29>
Royal Edinburgh Military Tattoo
The first public military tattoo in Edinburgh was entitled ``Something About a Soldier ''and took place at the Ross Bandstand, Princes Street Gardens, in 1949.
The first official Edinburgh Military Tattoo was held in 1950 with eight items in the programme. It drew some 6,000 spectators seated in simple bench and
scaffold structures around the north, south, and east sides of the Edinburgh Castle esplanade. In 1952, the capacity of the stands was increased to accommodate
a nightly audience of 7,700, allowing 160,000 to watch the multiple live performances.
</item 29>

<item 30>
Cornwall Council
On 5 December 2007, the Government confirmed that Cornwall was one of five councils that would move to unitary status. This was enacted by statutory instrument
as part of the 2009 structural changes to local government in England, The changes took effect on 1 April 2009. On that date the six districts and Cornwall
County Council were abolished and were replaced by Cornwall Council.
</item 30>

<item 31>
Kindergarten
Some nurseries are attached to state infant or primary schools, but many are provided by the private sector. The Scottish government provides funding so that
all children from the age of three until they start compulsory school can attend five sessions per week of two and a half hours each, either in state-run or
private nurseries. Working parents can also receive from their employers childcare worth £55 per week free of income tax, which is typically enough to pay for
one or two days per week.
</item 31>

<item 32>
Official Languages Act (Canada)
In 1969, the law was adopted with all - party support in the House of Commons. Despite this, there was not universal support for the law. The premiers of the
three Prairie provinces requested, early in 1969, that the Official Languages Bill be referred to the Supreme Court of Canada to determine its
constitutionality. They maintained, along with JT Thorson, the former president of the Exchequer Court of Canada, that the bill was outside the powers of the
Parliament of Canada. The reference to the court was never made, but the legal question was resolved in 1974, when the Supreme Court ruled, in Jones v. Attorney
General of New Brunswick, that the subject matter of the bill was within federal jurisdiction.
</item 32>

<item 33>
1979 Japanese general election
Results of the 1979 general election in Japan for the House of Representatives. A total of 511 seats were contested:
</item 33>

<item 34>
Scottish Parliament
Reserved matters are subjects that are outside the legislative competence of the Scotland Parliament. The Scottish Parliament is unable to legislate on such
issues that are reserved to, and dealt with at, Westminster (and where Ministerial functions usually lie with UK Government ministers). These include abortion,
broadcasting policy, civil service, common markets for UK goods and services, constitution, electricity, coal, oil, gas, nuclear energy, defence and national
security, drug policy, employment, foreign policy and relations with Europe, most aspects of transport safety and regulation, National Lottery, protection of
borders, social security and stability of UK's fiscal, economic and monetary system.
</item 34>

<item 35>
Protestantism
There are more than 900 million Protestants worldwide,[ad] among approximately 2.4 billion Christians.[ae] In 2010, a total of more than 800 million included
300 million in Sub-Saharan Africa, 260 million in the Americas, 140 million in Asia-Pacific region, 100 million in Europe and 2 million in Middle East-North
Africa. Protestants account for nearly forty percent of Christians worldwide and more than one tenth of the total human population. Various estimates put the
percentage of Protestants in relation to the total number of world's Christians at 33%, 36%, 36.7%, and 40%, while in relation to the world's population at
11.6% and 13%.
</item 35>

<item 36>
Scottish Parliament
Committees comprise a small number of MSPs, with membership reflecting the balance of parties across Parliament. There are different committees with their
functions set out in different ways. Mandatory Committees are committees which are set down under the Scottish Parliament's standing orders, which govern their
remits and proceedings. The current Mandatory Committees in the fourth Session of the Scottish Parliament are: Public Audit; Equal Opportunities; European and
External Relations; Finance; Public Petitions; Standards, Procedures and Public Appointments; and Delegated Powers and Law Reform.
</item 36>

<item 37>
Senate of Pakistan
First convened in 1973, the Senate's composition and powers are established by the Article 59 of the Constitution of Pakistan. Each province of Pakistan are
represented by fourteen senators and eight senators from the tribal areas regardless of population, who serve staggered six-year terms. The Senate secretariat
is located in the east wing of the Parliament Building; the National Assembly convenes in the west wing of the same building.
</item 37>

<item 38>
List of members of the 16th Lok Sabha
No. Constituency Name of elected M.P. Party affiliation Gurdaspur Vinod Khanna (Died on 27 April 2017) Bharatiya Janata Party Sunil Jakhar (Elected on 15
October 2017) Indian National Congress Amritsar Amarinder Singh (Resigned on 23 November 2016) Indian National Congress Gurjeet Singh Aujla (Elected on 11 March
2017) Indian National Congress Khadoor Sahib Ranjit Singh Brahmpura Shiromani Akali Dal Jalandhar Santokh Singh Chaudhary Indian National Congress 5 Hoshiarpur
Vijay Sampla Bharatiya Janata Party 6 Anandpur Sahib Prem Singh Chandumajra Shiromani Akali Dal 7 Ludhiana Ravneet Singh Bittu Indian National Congress 8
Fatehgarh Sahib Harinder Singh Khalsa Aam Aadmi Party 9 Faridkot Sadhu Singh Aam Aadmi Party 10 Ferozpur Sher Singh Ghubaya Shiromani Akali Dal 11 Bathinda
Harsimrat Kaur Badal
</item 38>

<item 39>
National Assembly of Pakistan
The Pakistani National Assembly (Urdu: قومی اسمبلئ پاکستان ‬ ‎ -- Qaumī Asimbli'e Pākistān); is the lower house of the bicameral Majlis - e-Shura, which also
comprises the President of Pakistan and Senate (upper house). The National Assembly and the Senate both convene at Parliament House in Islamabad. The National
Assembly is a democratically elected body consisting of a total of 332 members who are referred to as Members of the National Assembly (MNAs), of which 272 are
directly elected members and 70 reserved seats for women and religious minorities. A political party must secure 172 seats to obtain and preserve a majority.
</item 39>

<item 40>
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
</item 40>

<item 41>
Conservative Party (UK)
The Conservative Party, officially the Conservative and Unionist Party, is a centre - right political party in the United Kingdom. It is currently the governing
party, having been so since the 2010 general election, where a coalition government with the Liberal Democrats was formed. In 2015, the Conservatives led by
David Cameron won a surprise majority and formed the first Conservative majority government since 1992. However, the 2017 snap election on Thursday 8 June
resulted in a hung parliament, and the Conservatives lost their parliamentary majority. They are reliant on the support of a Northern Irish political party, the
Democratic Unionist Party (DUP), in order to command a majority in the House of Commons through a confidence - and - supply deal. The party leader, Theresa May,
has served as both Leader of the Conservative Party and Prime Minister since 13 July 2016. It is the largest party in local government with 9,237 councillors.
The Conservative Party is one of the two major contemporary political parties in the United Kingdom, the other being its modern rival, the Labour Party.
</item 41>

<item 42>
Roman Catholic Archdiocese of Washington
Archdiocese of Washington Archidioecesis Vashingtonensis Location Country United States Territory District of Columbia plus counties of Montgomery, Prince
George's, St. Mary's, Calvert, and Charles in Maryland Ecclesiastical province Washington Statistics Area 2,104 sq mi (5,450 km) Population - Total - Catholics
(as of 2014) 2,867,377 630,823 (22.0%) Parishes 139 Information Denomination Roman Catholic Rite Roman Rite Established November 15, 1947 (70 years ago)
Cathedral Cathedral of St. Matthew the Apostle Patron saint St. Matthew Current leadership Pope Francis Metropolital Archbishop Cardinal Donald Wuerl Auxiliary
Bishops Mario E. Dorsonville Roy Edward Campbell Emeritus Bishops Theodore Edgar Cardinal McCarrick Francisco González Valer Website www.adw.org
</item 42>

<item 43>
House of Representatives (Nigeria)
The current House of Representatives, formed following elections held in April 2015, has a total of 360 members who are elected in single - member
constituencies using the simple majority (or first - past - the - post) system. Members serve four - year terms. The Speaker of the Nigerian House of
Representatives is the presiding officer of the house.
</item 43>

<item 44>
Government Statistical Service
The Government Statistical Service (GSS) is the community of all civil servants who work in the collection, production and communication of UK official
statistics. It includes not only statisticians, but also economists, social researchers, IT professionals, and secretarial and clerical staff. Members of the
GSS work in the Office for National Statistics, most UK Government departments, and the devolved administrations. The GSS publishes around 2,000 sets of
statistics each year, as well as providing professional advice and
</item 44>

<item 45>
Stirling City Choir
Stirling City Choir was formed in 1951 as Stirling Choral Union. It is a large mixed voice choir based in Stirling, Scotland, which has performed a variety of
mainstream choral works as well as original compositions by members of the choir.
</item 45>

<item 46>
Westminster Abbey
The chapter house was built concurrently with the east parts of the abbey under Henry III, between about 1245 and 1253. It was restored by Sir George Gilbert
Scott in 1872. The entrance is approached from the east cloister walk and includes a double doorway with a large tympanum above.
</item 46>

<item 47>
Presbyterianism
Local congregations of churches which use presbyterian polity are governed by sessions made up of representatives of the congregation (elders); a conciliar
approach which is found at other levels of decision-making (presbytery, synod and general assembly).
</item 47>

<item 48>
Edward Pugh
He was educated at Leeds University and the College of the Resurrection, Mirfield. Ordained in 1934 he began his career with a curacy at Staveley, Derbyshire.
From here he became Vicar of Norwell, Nottinghamshire and then Harrington, Cumbria along with his appointment as the first Archdeacon of West Cumberland.
Appointment to the episcopate followed in 1970 — he was consecrated at York Minster on Michaelmas day (29 September) 1970 — and he retired nine years later.
</item 48>

<item 49>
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
</item 49>

<item 50>
Hung parliament
Since the elections of 1929, there have been three general elections that resulted in hung parliaments in the UK.  The first was the election in February 1974,
and the ensuing parliament lasted only until October. The second was the May 2010 election, the result of which was a hung parliament with the Conservative
party as the largest single party. The results for the 3 main parties were: Conservatives 306, Labour 258, Liberal Democrats 57. The third one resulted from the
snap election held in June 2017 that had been called for by Theresa May in order to strengthen her majority heading into Brexit negotiations later in 2017.
However, this election backfired on May and her Conservative Party, resulting in a hung parliament after the snap election.The formation of the coalition
resulting from the 2010 election led to the Fixed-term Parliaments Act 2011, which instituted fixed five-year Parliaments and transferred the power to call
early elections from the Prime Minister to Parliament itself.
</item 50>

<item 51>
2017 United Kingdom general election
The United Kingdom general election of 2017 took place on Thursday 8 June. Each of the 650 constituencies elected one Member of Parliament (MP) to the House of
Commons. Under the Fixed - term Parliaments Act 2011 an election had not been due until 7 May 2020, but a call by Prime Minister Theresa May for a snap election
was ratified by the necessary supermajority in a 522 - 13 vote in the House of Commons on 19 April 2017.
</item 51>

<item 52>
Arthur's Seat
Like the rock on which Edinburgh Castle is built, it was formed by an extinct volcano system of Carboniferous age (lava samples have been dated at 341 to 335
million years old), which was eroded by a glacier moving from west to east during the Quaternary (approximately the last two million years), exposing rocky
crags to the west and leaving a tail of material swept to the east. This is how the Salisbury Crags formed and became basalt cliffs between Arthur's Seat and
the city centre. From some angles, Arthur's Seat resembles a lion couchant. Two of the several extinct vents make up the 'Lion's Head' and the 'Lion's Haunch'.
</item 52>

<item 53>
Presbyterianism
Presbyterian history is part of the history of Christianity, but the beginning of Presbyterianism as a distinct movement occurred during the 16th - century
Protestant Reformation. As the Catholic Church resisted the reformers, several different theological movements splintered from the Church and bore different
denominations. Presbyterianism was especially influenced by the French theologian John Calvin, who is credited with the development of Reformed theology, and
the work of John Knox, a Scotsman and a Roman Catholic Priest, who studied with Calvin in Geneva, Switzerland. He brought back Reformed teachings to Scotland.
The Presbyterian church traces its ancestry back primarily to England and Scotland. In August 1560 the Parliament of Scotland adopted the Scots Confession as
the creed of the Scottish Kingdom. In December 1560, the First Book of Discipline was published, outlining important doctrinal issues but also establishing
regulations for church government, including the creation of ten ecclesiastical districts with appointed superintendents which later became known as
presbyteries.
</item 53>

<item 54>
Catholic Church in England and Wales
The English Church was brought back under papal authority in 1553 and doctrinal and liturgical conformity at the beginning of the reign of Queen Mary I. The
restoration of papal authority was celebrated by the majority of the nation and enforced by the Marian persecutions against Protestants. Her harshness was a
success but at the cost of alienating a fairly large section of English society which had been moving away from some traditional Catholic devotional practices.
The English it seems were quite caught up with the reforming movement on the Continent. At the time they were neither Calvinist nor Lutheran, but certainly
leaning toward Protestantism (and by the late 16th century, were certainly Protestant).
</item 54>

<item 55>
Scottish Parliament
The party, or parties, that hold the majority of seats in the Parliament forms the Scottish Government. In contrast to many other parliamentary systems,
Parliament elects a First Minister from a number of candidates at the beginning of each parliamentary term (after a general election). Any member can put their
name forward to be First Minister, and a vote is taken by all members of Parliament. Normally, the leader of the largest party is returned as First Minister,
and head of the Scottish Government. Theoretically, Parliament also elects the Scottish Ministers who form the government of Scotland and sit in the Scottish
cabinet, but such ministers are, in practice, appointed to their roles by the First Minister. Junior ministers, who do not attend cabinet, are also appointed to
assist Scottish ministers in their departments. Most ministers and their juniors are drawn from amongst the elected MSPs, with the exception of Scotland's Chief
Law Officers: the Lord Advocate and the Solicitor General. Whilst the First Minister chooses the ministers – and may decide to remove them at any time – the
formal appointment or dismissal is made by the Sovereign.
</item 55>

<item 56>
Eswatini
83% of the total population adheres to Christianity, making it the most common religion in Swaziland. Anglican, Protestant and indigenous African churches,
including African Zionist, constitute the majority of the Christians (40%), followed by Roman Catholicism at 20% of the population. On 18 July 2012, Ellinah
Wamukoya, was elected Anglican Bishop of Swaziland, becoming the first woman to be a bishop in Africa. 15% of the population follows traditional religions;
other non-Christian religions practised in the country include Islam (1%), the Bahá'í Faith (0.5%), and Hinduism (0.2%). There are 14 Jewish families.
</item 56>

<item 57>
Presbyterianism
Following the restoration of the monarchy in 1660, Charles II, despite the initial support that he received from the Covenanters, reinstated an episcopal form
of government on the church.
</item 57>

<item 58>
Political party
At the same time, the political party reached its modern form, with a membership disciplined through the use of a party whip and the implementation of efficient
structures of control. The Home Rule League Party, campaigning for Home Rule for Ireland in the British Parliament was fundamentally changed by the great Irish
political leader Charles Stewart Parnell in the 1880s. In 1882, he changed his party's name to the Irish Parliamentary Party and created a well-organized grass
roots structure, introducing membership to replace "ad hoc" informal groupings. He created a new selection procedure to ensure the professional selection of
party candidates committed to taking their seats, and in 1884 he imposed a firm 'party pledge' which obliged MPs to vote as a bloc in parliament on all
occasions. The creation of a strict party whip and a formal party structure was unique at the time. His party's efficient structure and control contrasted with
the loose rules and flexible informality found in the main British parties; – they soon came to model themselves on the Parnellite model.
</item 58>

<item 59>
King James Version
In May 1601, King James VI of Scotland attended the General Assembly of the Church of Scotland at St Columba's Church in Burntisland, Fife, at which proposals
were put forward for a new translation of the Bible into English. Two years later, he ascended to the throne of England as King James I of England.
</item 59>

<item 60>
Scottish Parliament
Parliamentary time is also set aside for question periods in the debating chamber. A "General Question Time" takes place on a Thursday between 11:40 a.m. and 12
p.m. where members can direct questions to any member of the Scottish Government. At 2.30pm, a 40-minute long themed "Question Time" takes place, where members
can ask questions of ministers in departments that are selected for questioning that sitting day, such as health and justice or education and transport. Between
12 p.m. and 12:30 p.m. on Thursdays, when Parliament is sitting, First Minister's Question Time takes place. This gives members an opportunity to question the
First Minister directly on issues under their jurisdiction. Opposition leaders ask a general question of the First Minister and then supplementary questions.
Such a practice enables a "lead-in" to the questioner, who then uses their supplementary question to ask the First Minister any issue. The four general
questions available to opposition leaders are:
</item 60>

<item 61>
New Zealand
Christianity is the predominant religion in New Zealand, although its society is among the most secular in the world. In the 2013 census, 55.0% of the
population identified with one or more religions, including 49.0% identifying as Christians. Another 41.9% indicated that they had no religion. The main
Christian denominations are, by number of adherents, Roman Catholicism (12.6%), Anglicanism (11.8%), Presbyterianism (8.5%) and "Christian not further defined"
(i.e. people identifying as Christian but not stating the denomination, 5.5%). The Māori-based Ringatū and Rātana religions (1.4%) are also Christian in origin.
Immigration and demographic change in recent decades has contributed to the growth of minority religions, such as Hinduism (2.1%), Buddhism (1.5%), Islam (1.2%)
and Sikhism (0.5%). The Auckland Region exhibited the greatest religious diversity.
</item 61>

<item 62>
Presbyterianism
Presbyterian denominations that trace their heritage to the British Isles usually organise their church services inspired by the principles in the Directory of
Public Worship, developed by the Westminster Assembly in the 1640s. This directory documented Reformed worship practices and theology adopted and developed over
the preceding century by British Puritans, initially guided by John Calvin and John Knox. It was enacted as law by the Scottish Parliament, and became one of
the foundational documents of Presbyterian church legislation elsewhere.
</item 62>

<item 63>
Myanmar
According to Pew Research, 7% of the population identifies as Christian; 4% as Muslim; 1% follows traditional animistic beliefs; and 2% follow other religions,
including Mahayana Buddhism, Hinduism, and East Asian religions. However, according to a US State Department's 2010 international religious freedom report,
official statistics are alleged to underestimate the non-Buddhist population. Independent researchers put the Muslim population at 6 to 10% of the
population[citation needed]. Jehovah's Witnesses have been present since 1914 and have about 80 congregations around the country and a branch office in Yangon
publishing in 16 languages. A tiny Jewish community in Rangoon had a synagogue but no resident rabbi to conduct services.
</item 63>

<item 64>
Huguenots
Louis XIV gained the throne in 1643 and acted increasingly aggressively to force the Huguenots to convert. At first he sent missionaries, backed by a fund to
financially reward converts to Catholicism. Then he imposed penalties, closed Huguenot schools and excluded them from favored professions. Escalating, he
instituted dragonnades, which included the occupation and looting of Huguenot homes by military troops, in an effort to forcibly convert them. In 1685, he
issued the Edict of Fontainebleau, revoking the Edict of Nantes and declaring Protestantism illegal.[citation needed]
</item 64>

<item 65>
Federalism
Some Christians argue that the earliest source of political federalism (or federalism in human institutions; in contrast to theological federalism) is the
ecclesiastical federalism found in the Bible. They point to the structure of the early Christian Church as described (and prescribed, as believed by many) in
the New Testament. In their arguments, this is particularly demonstrated in the Council of Jerusalem, described in Acts chapter 15, where the Apostles and
elders gathered together to govern the Church; the Apostles being representatives of the universal Church, and elders being such for the local church. To this
day, elements of federalism can be found in almost every Christian denomination, some more than others.
</item 65>

<item 66>
Parliament
In the United Kingdom, Parliament consists of the House of Commons, the House of Lords, and the Monarch. The House of Commons is composed of 650 (soon to be
600) members who are directly elected by British citizens to represent single - member constituencies. The leader of a Party that wins more than half the seats,
or less than half but is able to gain the support of smaller parties to achieve a majority in the house is invited by the Monarch to form a government. The
House of Lords is a body of long - serving, unelected members: Lords Temporal - 92 of whom inherit their titles (and of whom 90 are elected internally by
members of the House to lifetime seats), 588 of whom have been appointed to lifetime seats, and Lords Spiritual - 26 bishops, who are part of the house while
they remain in office.
</item 66>

<item 67>
Scottish Parliament
Much of the work of the Scottish Parliament is done in committee. The role of committees is stronger in the Scottish Parliament than in other parliamentary
systems, partly as a means of strengthening the role of backbenchers in their scrutiny of the government and partly to compensate for the fact that there is no
revising chamber. The principal role of committees in the Scottish Parliament is to take evidence from witnesses, conduct inquiries and scrutinise legislation.
Committee meetings take place on Tuesday, Wednesday and Thursday morning when Parliament is sitting. Committees can also meet at other locations throughout
Scotland.
</item 67>

<item 68>
Political party
The UK political system, while technically a multi-party system, has functioned generally as a two-party (sometimes called a "two-and-a-half party") system;
since the 1920s the two largest political parties have been the Conservative Party and the Labour Party. Before the Labour Party rose in British politics the
Liberal Party was the other major political party along with the Conservatives. Though coalition and minority governments have been an occasional feature of
parliamentary politics, the first-past-the-post electoral system used for general elections tends to maintain the dominance of these two parties, though each
has in the past century relied upon a third party to deliver a working majority in Parliament. (A plurality voting system usually leads to a two-party system, a
relationship described by Maurice Duverger and known as Duverger's Law.) There are also numerous other parties that hold or have held a number of seats in
Parliament.
</item 68>

<item 69>
Westminster Abbey
Westminster Abbey is a collegiate church governed by the Dean and Chapter of Westminster, as established by Royal charter of Queen Elizabeth I in 1560, which
created it as the Collegiate Church of St Peter Westminster and a Royal Peculiar under the personal jurisdiction of the Sovereign. The members of the Chapter
are the Dean and four canons residentiary, assisted by the Receiver General and Chapter Clerk. One of the canons is also Rector of St Margaret's Church,
Westminster, and often holds also the post of Chaplain to the Speaker of the House of Commons.
</item 69>

<item 70>
French Directory
The Directory was a five - member committee which governed France from 1795, when it replaced the Committee of Public Safety. On 9 November 1799, it was
overthrown by Napoleon Bonaparte in the Coup of 18 Brumaire and replaced by the French Consulate. It gave its name to the final four years of the French
Revolution.
</item 70>

<item 71>
Protestantism
The use of the phrases as summaries of teaching emerged over time during the Reformation, based on the overarching principle of sola scriptura (by scripture
alone). This idea contains the four main doctrines on the Bible: that its teaching is needed for salvation (necessity); that all the doctrine necessary for
salvation comes from the Bible alone (sufficiency); that everything taught in the Bible is correct (inerrancy); and that, by the Holy Spirit overcoming sin,
believers may read and understand truth from the Bible itself, though understanding is difficult, so the means used to guide individual believers to the true
teaching is often mutual discussion within the church (clarity).
</item 71>

<item 72>
Protestantism
Pentecostalism eventually spawned hundreds of new denominations, including large groups such as the Assemblies of God and the Church of God in Christ, both in
the United States and elsewhere. There are over 279 million Pentecostals worldwide, and the movement is growing in many parts of the world, especially the
global South. Since the 1960s, Pentecostalism has increasingly gained acceptance from other Christian traditions, and Pentecostal beliefs concerning Spirit
baptism and spiritual gifts have been embraced by non-Pentecostal Christians in Protestant and Catholic churches through the Charismatic Movement. Together,
Pentecostal and Charismatic Christianity numbers over 500 million adherents.
</item 72>

<item 73>
Andhra Pradesh Legislative Council
The Legislative Council of Andhra Pradesh (or the Andhra Pradesh Vidhan Parishad) is the upper house of the legislature of the Indian state of Andhra Pradesh;
the lower house being the Andhra Pradesh Vidhan Sabha. It is situated in the state capital of Hyderabad, and has 58 members. The Vidhan Parishad has been in
existence in two spells - from 1958 to 1985, and from 2007 till date.
</item 73>

<item 74>
Royal assent
The government, consisting of the monarch and the ministers, will then usually approve the proposal and the sovereign and one of the ministers signs the
proposal with the addition of an enacting clause, thereafter notifying the States General that "The King assents to the proposal." It has happened in
exceptional circumstances that the government does not approve a law that has been passed in parliament. In such a case, neither the monarch nor a minister will
sign the bill, notifying the States General that "The King will keep the proposal under advisement." A law that has received royal assent will be published in
the State Magazine, with the original being kept in the archives of the King's Offices.
</item 74>

<item 75>
Norfolk Island
Sixty-two percent of islanders are Christians. After the death of the first chaplain Rev G. H. Nobbs in 1884, a Methodist church was formed and in 1891 a
Seventh-day Adventist congregation led by one of Nobbs' sons. Some unhappiness with G. H. Nobbs, the more organised and formal ritual of the Church of England
service arising from the influence of the Melanesian Mission, decline in spirituality, the influence of visiting American whalers, literature sent by Christians
overseas impressed by the Pitcairn story, and the adoption of Seventh-day Adventism by the descendants of the mutineers still on Pitcairn, all contributed to
these developments. The Roman Catholic Church began work in 1957 and in the late 1990s a group left the former Methodist (then Uniting Church) and formed a
charismatic fellowship. In 2011, 34 percent of the ordinary residents identified as Anglican, 13 percent as Uniting Church, 12 percent as Roman Catholic and
three percent as Seventh-day Adventist. Nine percent were from other religions. Twenty four percent had no religion, and seven percent did not indicate a
religion.
</item 75>

<item 76>
National Assembly of Pakistan
The National Assembly of Pakistan (Urdu: قومی اسمبلئ پاکستان ‬ ‎) is the lower house of the bicameral Majlis - e-Shura, which also comprises the President of
Pakistan and Senate of Pakistan (upper house). The National Assembly and the Senate both convene at Parliament House in Islamabad. The National Assembly is a
democratically elected body consisting of a total of 342 members who are referred to as Members of the National Assembly (MNAs), of which 272 are directly
elected members and 70 reserved seats for women and religious minorities. A political party must secure 137 seats to obtain and preserve a majority.
</item 76>

<item 77>
Lord Borthwick
Alexander Nisbet relates that "the first of this ancient and noble family came from Hungary to Scotland, in the retinue of Queen Margaret, in the reign of
Malcolm Canmore, "anno Domini" 1057. A Thomas de Borthwick is mentioned in a charter of Sir Robert Lauder of Quarrelwood, in the reign of King Alexander II."
</item 77>

<item 78>
Presbyterianism
John Knox (1505–1572), a Scot who had spent time studying under Calvin in Geneva, returned to Scotland and urged his countrymen to reform the Church in line
with Calvinist doctrines. After a period of religious convulsion and political conflict culminating in a victory for the Protestant party at the Siege of Leith
the authority of the Church of Rome was abolished in favour of Reformation by the legislation of the Scottish Reformation Parliament in 1560. The Church was
eventually organised by Andrew Melville along Presbyterian lines to become the national Church of Scotland. King James VI and I moved the Church of Scotland
towards an episcopal form of government, and in 1637, James' successor, Charles I and William Laud, the Archbishop of Canterbury, attempted to force the Church
of Scotland to use the Book of Common Prayer. What resulted was an armed insurrection, with many Scots signing the Solemn League and Covenant. The Covenanters
would serve as the government of Scotland for nearly a decade, and would also send military support to the Parliamentarians during the English Civil War.
</item 78>

<item 79>
Aberdeen
The Aberdeen area has seen human settlement for at least 8,000 years. The city began as two separate burghs: Old Aberdeen at the mouth of the river Don; and New
Aberdeen, a fishing and trading settlement, where the Denburn waterway entered the river Dee estuary. The earliest charter was granted by William the Lion in
1179 and confirmed the corporate rights granted by David I. In 1319, the Great Charter of Robert the Bruce transformed Aberdeen into a property-owning and
financially independent community. Granted with it was the nearby Forest of Stocket, whose income formed the basis for the city's Common Good Fund which still
benefits Aberdonians. During the Wars of Scottish Independence, Aberdeen was under English rule, so Robert the Bruce laid siege to Aberdeen Castle before
destroying it in 1308, followed by the massacring of the English garrison. The city was burned by Edward III of England in 1336, but was rebuilt and extended.
The city was strongly fortified to prevent attacks by neighbouring lords, but the gates were removed by 1770.
</item 79>

<item 80>
Presbyterianism
The biggest Presbyterian church is the National Presbyterian Church in Mexico (Iglesia Nacional Presbiteriana de México), which has around 2,500,000 members and
associates and 3000 congregations, but there are other small denominations like the Associate Reformed Presbyterian Church in Mexico which was founded in 1875
by the Associate Reformed Church in North America. The Independent Presbyterian Church and the Presbyterian Reformed Church in Mexico, the National Conservative
Presbyterian Church in Mexico are existing churches in the Reformed tradition.
</item 80>

<item 81>
Marshall Islands
Legislative power lies with the Nitijela. The upper house of Parliament, called the Council of Iroij, is an advisory body comprising twelve tribal chiefs. The
executive branch consists of the President and the Presidential Cabinet, which consists of ten ministers appointed by the President with the approval of the
Nitijela. The twenty-four electoral districts into which the country is divided correspond to the inhabited islands and atolls. There are currently four
political parties in the Marshall Islands: Aelon̄ Kein Ad (AKA), United People's Party (UPP), Kien Eo Am (KEA) and United Democratic Party (UDP). Rule is shared
by the AKA and the UDP. The following senators are in the legislative body:
</item 81>

<item 82>
Monarchy of the United Kingdom
In 1714, Queen Anne was succeeded by her second cousin, and Sophia's son, George I, Elector of Hanover, who consolidated his position by defeating Jacobite
rebellions in 1715 and 1719. The new monarch was less active in government than many of his British predecessors, but retained control over his German kingdoms,
with which Britain was now in personal union. Power shifted towards George's ministers, especially to Sir Robert Walpole, who is often considered the first
British prime minister, although the title was not then in use. The next monarch, George II, witnessed the final end of the Jacobite threat in 1746, when the
Catholic Stuarts were completely defeated. During the long reign of his grandson, George III, Britain's American colonies were lost, the former colonies having
formed the United States of America, but British influence elsewhere in the world continued to grow, and the United Kingdom of Great Britain and Ireland was
created by the Acts of Union 1800.
</item 82>

<item 83>
Union territory
The Parliament of India can pass a law to amend the Constitution and provide a Legislature with elected Members and a Chief Minister for a Union Territory, as
it has done for Delhi and Puducherry. In general, The President of India appoints an administrator or lieutenant - governor for each UT. There are seven union
territories, including Chandigarh, the joint capital of Punjab and Haryana.
</item 83>

<item 84>
Presbyterianism
The roots of Presbyterianism lie in the European Reformation of the 16th century; the example of John Calvin's Geneva being particularly influential. Most
Reformed churches which trace their history back to Scotland are either presbyterian or congregationalist in government. In the twentieth century, some
Presbyterians played an important role in the ecumenical movement, including the World Council of Churches. Many Presbyterian denominations have found ways of
working together with other Reformed denominations and Christians of other traditions, especially in the World Communion of Reformed Churches. Some Presbyterian
churches have entered into unions with other churches, such as Congregationalists, Lutherans, Anglicans, and Methodists. Presbyterians in the United States came
largely from Scotch-Irish immigrants communities, and also from New England Yankee communities that had originally been Congregational but changed because of an
agreed-upon "Plan of Union of 1801" for frontier areas.
</item 84>

<item 85>
Congress of Deputies
The deputies' term of office finishes four years after their election or when the Cortes are dissolved, which can take place jointly or separately with the
dissolution of the Senate. The dissolution's right belongs to the Monarch who exercises it by request of the President of the Government after the deliberation
of the Council of Ministers and under its sole responsibility. The dissolution of the Cortes also takes place if there is a failed legislature or two months
after a failed investiture session, in this case the Sovereign dissolves the house with the countersign of the President of the Congress of Deputies. During
their mandate, the deputies have some guarantees and privileges in order to carry their responsibilities out according to Section 97 of the Spanish
Constitution.
</item 85>

<item 86>
Cork (city)
While local government in Ireland has limited powers in comparison with other countries, the council has responsibility for planning, roads, sanitation,
libraries, street lighting, parks, and a number of other important functions. Cork City Council has 31 elected members representing six electoral wards. The
members are affiliated to the following political parties: Fine Gael (5 members), Fianna Fáil (10 members), Sinn Féin (8 members), Anti-Austerity Alliance (3
members), Workers' Party (1 member), Independents (4 members). Certain councillors are co-opted to represent the city at the South-West Regional Authority. A
new Lord Mayor of Cork is chosen in a vote by the elected members of the council under a D'Hondt system count.
</item 86>

<item 87>
List of members of the 16th Lok Sabha
Shiromani Akali Dal 11 Bathinda Harsimrat Kaur Badal Shiromani Akali Dal 12 Sangrur Bhagwant Mann Aam Aadmi Party 13 Patiala Dharam Vira Gandhi Aam Aadmi Party
</item 87>

<item 88>
Scott Petri
Scott Petri (born 1960) was a member of the Pennsylvania House of Representatives from the 178th Legislative District. He was the Chairman of House Urban
Affairs and the House Ethics Committee. He also served as a member of the Liquor Control Committees. Petri currently serves as executive director of the
Philadelphia Parking Authority.
</item 88>

<item 89>
Protestantism
In European countries which were most profoundly influenced by the Reformation, Protestantism still remains the most practiced religion. These include the
Nordic countries and the United Kingdom. In other historical Protestant strongholds such as Germany, the Netherlands, Switzerland, Latvia, Estonia and Hungary,
it remains one of the most popular religions. Although Czech Republic was the site of one of the most significant pre-reformation movements, there are only few
Protestant adherents; mainly due to historical reasons like persecution of Protestants by the Catholic Habsburgs, restrictions during the Communist rule, and
also the ongoing secularization. Over the last several decades, religious practice has been declining as secularization has increased. According to a 2012 study
about Religiosity in the European Union in 2012 by Eurobarometer, Protestants made up 12% of the EU population. According to Pew Research Center, Protestants
constituted nearly one fifth (or 17.8%) of the continent's Christian population in 2010. Clarke and Beyer estimate that Protestants constituted 15% of all
Europeans in 2009, while Noll claims that less than 12% of them lived in Europe in 2010.
</item 89>

<item 90>
Constitutional Convention (United States)
Outside the Convention in Philadelphia, there was a national convening of the Society of the Cincinnati. Washington was said to be embarrassed. The 1776 ``old
republican ''delegates like Elbridge Gerry (MA) found anything military or hereditary anathema. The Presbyterian Synod of Philadelphia and New York convention
was meeting to redefine its Confession, dropping the faith requirement for civil authority to prohibit false worship. Protestant Episcopalian Washington
attended a Roman Catholic Mass and dinner. Revolution veteran Jonas Phillips, of the Mikveh Israel Synagogue, petitioned the Convention to avoid a national oath
including belief in both Old and New Testaments. Merchants of Providence, Rhode Island, petitioned for consideration, though their Assembly had not sent a
delegation.
</item 90>

<item 91>
Scottish Parliament
The debating chamber of the Scottish Parliament has seating arranged in a hemicycle, which reflects the desire to encourage consensus amongst elected members.
There are 131 seats in the debating chamber. Of the total 131 seats, 129 are occupied by the Parliament's elected MSPs and 2 are seats for the Scottish Law
Officers – the Lord Advocate and the Solicitor General for Scotland, who are not elected members of the Parliament but are members of the Scottish Government.
As such the Law Officers may attend and speak in the plenary meetings of the Parliament but, as they are not elected MSPs, cannot vote. Members are able to sit
anywhere in the debating chamber, but typically sit in their party groupings. The First Minister, Scottish cabinet ministers and Law officers sit in the front
row, in the middle section of the chamber. The largest party in the Parliament sits in the middle of the semicircle, with opposing parties on either side. The
Presiding Officer, parliamentary clerks and officials sit opposite members at the front of the debating chamber.
</item 91>

<item 92>
Scottish Parliament
Parliament typically sits Tuesdays, Wednesdays and Thursdays from early January to late June and from early September to mid December, with two-week recesses in
April and October. Plenary meetings in the debating chamber usually take place on Wednesday afternoons from 2 pm to 6 pm and on Thursdays from 9:15 am to 6 pm.
Chamber debates and committee meetings are open to the public. Entry is free, but booking in advance is recommended due to limited space. Meetings are broadcast
on the Parliament's own channel Holyrood.tv and on the BBC's parliamentary channel BBC Parliament. Proceedings are also recorded in text form, in print and
online, in the Official Report, which is the substantially verbatim transcript of parliamentary debates.
</item 92>

<item 93>
Succession to the British throne
Succession to the British throne is determined by descent, gender (for people born before October 2011), legitimacy, and religion. Under common law, the Crown
is inherited by a sovereign's children or by a childless sovereign's nearest collateral line. The Bill of Rights 1689 and the Act of Settlement 1701, restrict
succession to the throne to the legitimate Protestant descendants of Sophia of Hanover that are in ``communion with the Church of England ''. Spouses of Roman
Catholics were disqualified from 1689 until the law was amended in 2015. Protestant descendants of those excluded for being Roman Catholics are eligible.
</item 93>

<item 94>
Religion in the United States
The Catholic Church, 68,202,492 members The Southern Baptist Convention, 16,136,044 members The United Methodist Church, 7,679,850 members The Church of Jesus
Christ of Latter - day Saints, 6,157,238 members The Church of God in Christ, 5,499,875 members
</item 94>

<item 95>
Westminster Abbey
King Edward's Chair (or St Edward's Chair), the throne on which English and British sovereigns have been seated at the moment of coronation, is housed within
the abbey and has been used at every coronation since 1308. From 1301 to 1996 (except for a short time in 1950 when it was temporarily stolen by Scottish
nationalists), the chair also housed the Stone of Scone upon which the kings of Scots are crowned. Although the Stone is now kept in Scotland, in Edinburgh
Castle, at future coronations it is intended that the Stone will be returned to St Edward's Chair for use during the coronation ceremony.[citation needed]
</item 95>

<item 96>
Norfolk Island
Twenty four percent had no religion, and seven percent did not indicate a religion. Typical ordinary congregations in any church do not exceed 30 local
residents as of 2010[update]. The three older denominations have good facilities. Ministers are usually short-term visitors.
</item 96>

<item 97>
Saint Helena
There are fifteen seats in the Legislative Council of Saint Helena, a unicameral legislature, in addition to a Speaker and a Deputy Speaker. Twelve of the
fifteen members are elected in elections held every four years. The three ex officio members are the Chief Secretary, Financial Secretary and Attorney General.
The Executive Council is presided over by the Governor, and consists of three ex officio officers and five elected members of the Legislative Council appointed
by the Governor. There is no elected Chief Minister, and the Governor acts as the head of government. In January 2013 it was proposed that the Executive Council
would be led by a "Chief Councillor" who would be elected by the members of the Legislative Council and would nominate the other members of the Executive
Council. These proposals were put to a referendum on 23 March 2013 where they were defeated by 158 votes to 42 on a 10% turnout.
</item 97>

<item 98>
Scotland national rugby union team
``Flower of Scotland ''has been used since 1990 as Scotland's unofficial national anthem. It was written by Roy Williamson of The Corries in 1967, and adopted
by the SRU to replace`` God Save the Queen''. In the first year of using ``Flower of Scotland ''as an anthem, Scotland walked onto the pitch at the beginning of
the Five Nations Championship deciding match against England. This combination was explosive and Scotland went on to beat England 13 -- 7 and win the Five
Nations Championship with a Grand Slam.
</item 98>

<item 99>
United Church of Canada
The United Church of Canada (French: Église unie du Canada) is a mainline Reformed denomination and the largest Protestant Christian denomination in Canada, and
the largest Canadian Christian denomination after the Catholic Church. In 2011, Statistics Canada reported approximately 2 million people identifying as
adherents. The United Church was founded in 1925 as a merger of four Protestant denominations with a total combined membership of about 600,000 members: the
Methodist Church, Canada, the Congregational Union of Ontario and Quebec, two - thirds of the congregations of the Presbyterian Church in Canada, and the
Association of Local Union Churches, a movement predominantly of the Canadian Prairie provinces. The Canadian Conference of the Evangelical United Brethren
Church joined the United Church of Canada on January 1, 1968.
</item 99>

<item 100>
26th (Cameronian) Regiment of Foot
The 26th (Cameronian) Regiment of Foot was a Scottish infantry regiment of the British Army, active from 1689 to 1881. Although the regiment took the name of
its first colonel as The Earl of Angus's Regiment, it became popularly known as The Cameronians until 1751, when it was ranked as the 26th Foot. Under the
Childers Reforms it amalgamated with the 90th Regiment of Foot (Perthshire Volunteers) to form the Cameronians (Scottish Rifles) in 1881. The Cameronians were
themselves disbanded in 1968, meaning that no Army unit today perpetuates the lineage of the 26th Foot.
</item 100>
=== END ITEM id=66c523f9aae92b4e ===
