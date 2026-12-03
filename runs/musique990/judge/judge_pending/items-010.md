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

=== ITEM id=6ee28ffb47e8b644 ===
Gold sentences and facts:
Sentence 0: Phu Luong is a mountain in Vietnam. It has an elevation of above sea level. With a topographic prominence of it is the fourth most prominent peak in Indochina (comprising Vietnam, Laos, and Cambodia). Phu Luong is located within the Sơn La Province of Vietnam.
  Fact 0.0: Phu Luong is a mountain in Vietnam.
  Fact 0.1: Phu Luong has an elevation above sea level.
  Fact 0.2: Phu Luong has a topographic prominence.
  Fact 0.3: Phu Luong is the fourth most prominent peak in Indochina (comprising Vietnam, Laos, and Cambodia).
  Fact 0.4: Phu Luong is located within the Sơn La Province of Vietnam.
Sentence 1: Bon "John" Phan (born October 10, 1974 in Da Nang, Vietnam) is a Vietnamese-American professional poker player based in Stockton, California who is a two time World Series of Poker bracelet winner and is a winner and four time final tablist of World Poker Tour Championships.
  Fact 1.0: Bon "John" Phan was born on October 10, 1974 in Da Nang, Vietnam.
  Fact 1.1: Bon "John" Phan is a Vietnamese-American professional poker player.
  Fact 1.2: Bon "John" Phan is based in Stockton, California.
  Fact 1.3: Bon "John" Phan is a two-time World Series of Poker bracelet winner.
  Fact 1.4: Bon "John" Phan is a winner of World Poker Tour Championships.
  Fact 1.5: Bon "John" Phan is a four-time final tablist of World Poker Tour Championships.
Sentence 2: South Central Coast (Vietnamese: Duyên hải Nam Trung Bộ) is one of the regions of Vietnam. It consists of the independent municipality of Đà Nẵng and seven other provinces. The two southern provinces Ninh Thuận and Bình Thuận are sometimes seen as part of the Southeast region.The Paracel Islands (Hoàng Sa District), and Spratly Islands (Trường Sa District), are also part of this region.
  Fact 2.0: South Central Coast (Vietnamese: Duyên hải Nam Trung Bộ) is one of the regions of Vietnam.
  Fact 2.1: South Central Coast consists of the independent municipality of Đà Nẵng and seven other provinces.
  Fact 2.2: The two southern provinces, Ninh Thuận and Bình Thuận, are sometimes seen as part of the Southeast region.
  Fact 2.3: The Paracel Islands (Hoàng Sa District) are also part of the South Central Coast region.
  Fact 2.4: The Spratly Islands (Trường Sa District) are also part of the South Central Coast region.

Retrieved items:
<item 1>
An Phú District
An Phú is a district of An Giang Province in the Mekong Delta region of Vietnam on the border with Cambodia. An Phú juts out at the western edge of Vietnam into
Cambodia. As of 2003 the district had a population of 178,613. The district covers an area of 226 km². The district capital lies at An Phú town.
</item 1>

<item 2>
Phù Yên District
Phú Yên is a rural district of Sơn La Province in the Northwest region of Vietnam. As of 2003, the district had a population of 103,459. The district covers an
area of 1,227 km². The district capital lies at Phú Yên.
</item 2>

<item 3>
John Phan
Bon "John" Phan (born October 10, 1974 in Da Nang, Vietnam) is a Vietnamese-American professional poker player based in Stockton, California who is a two time
World Series of Poker bracelet winner and is a winner and four time final tablist of World Poker Tour Championships.
</item 3>

<item 4>
Lâm Đồng Province
Lâm Đồng () is a province located in the Central Highlands () region of Vietnam. Its capital is Da Lat. Lâm Đồng borders Khánh Hòa Province and Ninh Thuận
Province to the east, Đồng Nai Province to the southwest, Bình Thuận Province to the southeast, Đắk Lắk Province to the north, and Đắk Nông Province to the
northwest. It is the only Central Highlands province which does not share its western border with Cambodia.
</item 4>

<item 5>
Kon Tum Province
Kon Tum Province lies in the Central Highlands region of Vietnam and shares borders with Laos and Cambodia. It has an area of 9,934 square km and a population
of approximately 530,000. The economy is primarily agricultural.
</item 5>

<item 6>
Northeast (Vietnam)
The northern part junction with Vietnam-China border are the plateau (highland) turns from west to east are: Bắc Hà, Quản Bạ, Đồng Văn. Two first plateau has an
average elevation of 1000-1200m. Đồng Văn Plateau is 1600m. River and stream flowing through the plateau created a long and deep canyons. There are also some
small plain, which is Thất Khê, Lạng Sơn, Lộc Bình, Cao Bằng.
</item 6>

<item 7>
Cả River
The Cả River (Laotian: Nam Khan, Vietnamese: Sông Cả or better known as sông Lam or Lam River wikt:蓝) is a river in mainland Southeast Asia. It originates in
the Loi Mountains of Laos, crossing Laos's Xiangkhouang Province, Vietnam's Nghệ An and Hà Tĩnh provinces and empties into the Gulf of Tonkin, on the North
Central Coast of Vietnam, after a 512 km journey. The Cả River zone is classified as 300 km by the Vietnam Geographical Survey. The Bến Thủy bridge, crossing
into Bến Thủy, Vinh, crosses the Cả River on its Cửa Hội estuary.
</item 7>

<item 8>
South Central Coast
South Central Coast (Vietnamese: Duyên hải Nam Trung Bộ) is one of the regions of Vietnam. It consists of the independent municipality of Đà Nẵng and seven
other provinces. The two southern provinces Ninh Thuận and Bình Thuận are sometimes seen as part of the Southeast region.The Paracel Islands (Hoàng Sa
District), and Spratly Islands (Trường Sa District), are also part of this region.
</item 8>

<item 9>
Ban Nampo
Ban Nampo is a village in Vientiane Province, Laos. It is located north along Route 13 from Vang Vieng, not far from the eastern bank of the Nam Song River. The
Nam Po River flows into the Nam Song to the south. To the north is the village of Pak Pok.
</item 9>

<item 10>
Phú Lương (mountain)
Phu Luong is a mountain in Vietnam. It has an elevation of above sea level. With a topographic prominence of it is the fourth most prominent peak in Indochina
(comprising Vietnam, Laos, and Cambodia). Phu Luong is located within the Sơn La Province of Vietnam.
</item 10>
=== END ITEM id=6ee28ffb47e8b644 ===

=== ITEM id=6bb67f73f6604f71 ===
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
Presbyterianism
Local congregations of churches which use presbyterian polity are governed by sessions made up of representatives of the congregation (elders); a conciliar
approach which is found at other levels of decision-making (presbytery, synod and general assembly).
</item 1>

<item 2>
French Directory
The Directory was a five - member committee which governed France from 1795, when it replaced the Committee of Public Safety. On 9 November 1799, it was
overthrown by Napoleon Bonaparte in the Coup of 18 Brumaire and replaced by the French Consulate. It gave its name to the final four years of the French
Revolution.
</item 2>

<item 3>
Glorious Revolution
The Revolution permanently ended any chance of Catholicism becoming re-established in England. For British Catholics its effects were disastrous both socially
and politically: Catholics were denied the right to vote and sit in the Westminster Parliament for over a century; they were also denied commissions in the
army, and the monarch was forbidden to be Catholic or to marry a Catholic, this latter prohibition remaining in force until 2015. The Revolution led to limited
tolerance for Nonconformist Protestants, although it would be some time before they had full political rights. It has been argued, mainly by Whig historians,
that James's overthrow began modern English parliamentary democracy: the Bill of Rights 1689 has become one of the most important documents in the political
history of Britain and never since has the monarch held absolute power.
</item 3>

<item 4>
Aberdeen
The Aberdeen area has seen human settlement for at least 8,000 years. The city began as two separate burghs: Old Aberdeen at the mouth of the river Don; and New
Aberdeen, a fishing and trading settlement, where the Denburn waterway entered the river Dee estuary. The earliest charter was granted by William the Lion in
1179 and confirmed the corporate rights granted by David I. In 1319, the Great Charter of Robert the Bruce transformed Aberdeen into a property-owning and
financially independent community. Granted with it was the nearby Forest of Stocket, whose income formed the basis for the city's Common Good Fund which still
benefits Aberdonians. During the Wars of Scottish Independence, Aberdeen was under English rule, so Robert the Bruce laid siege to Aberdeen Castle before
destroying it in 1308, followed by the massacring of the English garrison. The city was burned by Edward III of England in 1336, but was rebuilt and extended.
The city was strongly fortified to prevent attacks by neighbouring lords, but the gates were removed by 1770.
</item 4>

<item 5>
Presbyterianism
Presbyterian denominations that trace their heritage to the British Isles usually organise their church services inspired by the principles in the Directory of
Public Worship, developed by the Westminster Assembly in the 1640s. This directory documented Reformed worship practices and theology adopted and developed over
the preceding century by British Puritans, initially guided by John Calvin and John Knox. It was enacted as law by the Scottish Parliament, and became one of
the foundational documents of Presbyterian church legislation elsewhere.
</item 5>

<item 6>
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
</item 6>

<item 7>
Stirling City Choir
Stirling City Choir was formed in 1951 as Stirling Choral Union. It is a large mixed voice choir based in Stirling, Scotland, which has performed a variety of
mainstream choral works as well as original compositions by members of the choir.
</item 7>

<item 8>
Presbyterianism
John Knox (1505–1572), a Scot who had spent time studying under Calvin in Geneva, returned to Scotland and urged his countrymen to reform the Church in line
with Calvinist doctrines. After a period of religious convulsion and political conflict culminating in a victory for the Protestant party at the Siege of Leith
the authority of the Church of Rome was abolished in favour of Reformation by the legislation of the Scottish Reformation Parliament in 1560. The Church was
eventually organised by Andrew Melville along Presbyterian lines to become the national Church of Scotland. King James VI and I moved the Church of Scotland
towards an episcopal form of government, and in 1637, James' successor, Charles I and William Laud, the Archbishop of Canterbury, attempted to force the Church
of Scotland to use the Book of Common Prayer. What resulted was an armed insurrection, with many Scots signing the Solemn League and Covenant. The Covenanters
would serve as the government of Scotland for nearly a decade, and would also send military support to the Parliamentarians during the English Civil War.
</item 8>

<item 9>
European Union law
[citation needed] Since Ireland refused to consent to changes in the Treaty of Lisbon 2007, there remains one Commissioner for each of the 28 member states,
including the President and the High Representative for Foreign and Security Policy (currently Federica Mogherini). The Commissioners (and most importantly, the
portfolios they will hold) are bargained over intensively by the member states. The Commissioners, as a block, are then subject to a qualified majority vote of
the Council to approve, and majority approval of the Parliament. The proposal to make the Commissioners be drawn from the elected Parliament, was not adopted in
the Treaty of Lisbon. This means Commissioners are, through the appointment process, the unelected subordinates of member state governments.
</item 9>

<item 10>
Scottish Parliament
Parliament typically sits Tuesdays, Wednesdays and Thursdays from early January to late June and from early September to mid December, with two-week recesses in
April and October. Plenary meetings in the debating chamber usually take place on Wednesday afternoons from 2 pm to 6 pm and on Thursdays from 9:15 am to 6 pm.
Chamber debates and committee meetings are open to the public. Entry is free, but booking in advance is recommended due to limited space. Meetings are broadcast
on the Parliament's own channel Holyrood.tv and on the BBC's parliamentary channel BBC Parliament. Proceedings are also recorded in text form, in print and
online, in the Official Report, which is the substantially verbatim transcript of parliamentary debates.
</item 10>

<item 11>
Roman Catholic Archdiocese of Washington
Archdiocese of Washington Archidioecesis Vashingtonensis Location Country United States Territory District of Columbia plus counties of Montgomery, Prince
George's, St. Mary's, Calvert, and Charles in Maryland Ecclesiastical province Washington Statistics Area 2,104 sq mi (5,450 km) Population - Total - Catholics
(as of 2014) 2,867,377 630,823 (22.0%) Parishes 139 Information Denomination Roman Catholic Rite Roman Rite Established November 15, 1947 (70 years ago)
Cathedral Cathedral of St. Matthew the Apostle Patron saint St. Matthew Current leadership Pope Francis Metropolital Archbishop Cardinal Donald Wuerl Auxiliary
Bishops Mario E. Dorsonville Roy Edward Campbell Emeritus Bishops Theodore Edgar Cardinal McCarrick Francisco González Valer Website www.adw.org
</item 11>

<item 12>
Speaker of the New Zealand House of Representatives
In New Zealand, the Speaker of the House of Representatives (Māori: Te Mana Whakawā o te Whare) is the individual who chairs the country's legislative body, the
New Zealand House of Representatives. The individual who holds the position is elected by members of the House from among their number in the first session
after each general election. The current Speaker is Trevor Mallard, who was initially elected on 7 November 2017.
</item 12>

<item 13>
Andy Kerr (Scottish politician)
Andy Kerr (born 17 March 1962, East Kilbride, South Lanarkshire) is a Scottish Labour politician and former Member of the Scottish Parliament for East Kilbride
constituency, a seat which he held from 1999 until 2011.
</item 13>

<item 14>
Democratic Party of Oregon
The Democratic Party of Oregon, based in Portland, is the official Oregon affiliate of the United States Democratic Party. It is recognized by the state of
Oregon as a major political party, along with the Oregon Republican Party. The State Central Committee, made up of two delegates elected from each of Oregon's
36 counties and one additional delegate for every 15,000 registered Democrats, is the main authoritative body of the party. After Oregon was admitted into the
Union in 1859, the Democratic party controlled the state. Oregon elected twice as many Democrats as Republicans between 1859 and 1879 in statewide elections for
governor, secretary of state, state treasurer, and congressmen. The party holds 38 members in the State House that has 60 representatives total, and 18 members
in the State Senate, out of 30 delegates total. The party also holds the Governor's office (Kate Brown), Attorney General (Ellen Rosenblum), Labor Commissioner
(Val Hoyle), and State Treasurer (Tobias Read). The Democrats also have both U.S senate positions in their state and send four of the five U.S House
representatives from Oregon to D.C.
</item 14>

<item 15>
Parliament
In the United Kingdom, Parliament consists of the House of Commons, the House of Lords, and the Monarch. The House of Commons is composed of 650 (soon to be
600) members who are directly elected by British citizens to represent single - member constituencies. The leader of a Party that wins more than half the seats,
or less than half but is able to gain the support of smaller parties to achieve a majority in the house is invited by the Monarch to form a government. The
House of Lords is a body of long - serving, unelected members: Lords Temporal - 92 of whom inherit their titles (and of whom 90 are elected internally by
members of the House to lifetime seats), 588 of whom have been appointed to lifetime seats, and Lords Spiritual - 26 bishops, who are part of the house while
they remain in office.
</item 15>

<item 16>
Scottish Parliament
Parliamentary time is also set aside for question periods in the debating chamber. A "General Question Time" takes place on a Thursday between 11:40 a.m. and 12
p.m. where members can direct questions to any member of the Scottish Government. At 2.30pm, a 40-minute long themed "Question Time" takes place, where members
can ask questions of ministers in departments that are selected for questioning that sitting day, such as health and justice or education and transport. Between
12 p.m. and 12:30 p.m. on Thursdays, when Parliament is sitting, First Minister's Question Time takes place. This gives members an opportunity to question the
First Minister directly on issues under their jurisdiction. Opposition leaders ask a general question of the First Minister and then supplementary questions.
Such a practice enables a "lead-in" to the questioner, who then uses their supplementary question to ask the First Minister any issue. The four general
questions available to opposition leaders are:
</item 16>

<item 17>
Catholic Church in England and Wales
The English Church was brought back under papal authority in 1553 and doctrinal and liturgical conformity at the beginning of the reign of Queen Mary I. The
restoration of papal authority was celebrated by the majority of the nation and enforced by the Marian persecutions against Protestants. Her harshness was a
success but at the cost of alienating a fairly large section of English society which had been moving away from some traditional Catholic devotional practices.
The English it seems were quite caught up with the reforming movement on the Continent. At the time they were neither Calvinist nor Lutheran, but certainly
leaning toward Protestantism (and by the late 16th century, were certainly Protestant).
</item 17>

<item 18>
United Church of Canada
The United Church of Canada (French: Église unie du Canada) is a mainline Reformed denomination and the largest Protestant Christian denomination in Canada, and
the largest Canadian Christian denomination after the Catholic Church. In 2011, Statistics Canada reported approximately 2 million people identifying as
adherents. The United Church was founded in 1925 as a merger of four Protestant denominations with a total combined membership of about 600,000 members: the
Methodist Church, Canada, the Congregational Union of Ontario and Quebec, two - thirds of the congregations of the Presbyterian Church in Canada, and the
Association of Local Union Churches, a movement predominantly of the Canadian Prairie provinces. The Canadian Conference of the Evangelical United Brethren
Church joined the United Church of Canada on January 1, 1968.
</item 18>

<item 19>
Canadian Armed Forces
The Armed Forces' 115,349 personnel are divided into a hierarchy of numerous ranks of officers and non-commissioned members. The governor general appoints, on
the advice of the prime minister, the Chief of the Defence Staff (CDS) as the highest ranking commissioned officer in the Armed Forces and who, as head of the
Armed Forces Council, is in command of the Canadian Forces. The Armed Forces Council generally operates from National Defence Headquarters (NDHQ) in Ottawa,
Ontario. On the Armed Forces Council sit the heads of Canadian Joint Operations Command and Canadian Special Operations Forces Command, the Vice Chief of the
Defence Staff, and the heads of the Royal Canadian Navy, the Canadian Army, the Royal Canadian Air Force and other key Level 1 organizations. The sovereign and
most other members of the Canadian Royal Family also act as colonels-in-chief, honorary air commodores, air commodores-in-chief, admirals, and captains-general
of Canadian Forces units, though these positions are ceremonial.
</item 19>

<item 20>
House of Commons of Canada
House of Commons of Canada Chambre des communes du Canada 42nd Parliament Type Type Lower House of the Parliament of Canada Leadership Speaker Geoff Regan,
Liberal Since December 3, 2015 Prime Minister Justin Trudeau, Liberal Since November 4, 2015 Leader of the Official Opposition Andrew Scheer, Conservative Since
May 27, 2017 Leader of the Government in the House of Commons Bardish Chagger, Liberal Since August 19, 2016 Opposition House Leader Candice Bergen,
Conservative Since September 15, 2016 Structure Seats 338 Political groups HM Government Liberal Party (183) HM Loyal Opposition Conservative Party (97) Other
Parties New Democratic Party (44) Bloc Québécois (10) Green Party (1) Independent (2) Vacant (1) Salary C $172,700 (sessional indemnity effective April 1, 2017)
Elections Voting system First - past - the - post Last election October 19, 2015 Next election Scheduled for October 21, 2019 Meeting place Centre Block --
Parliament Hill Ottawa Website www.ourcommons.ca
</item 20>

<item 21>
Conservative Party (UK)
The Conservative Party, officially the Conservative and Unionist Party, is a centre - right political party in the United Kingdom. It is currently the governing
party, having been so since the 2010 general election, where a coalition government with the Liberal Democrats was formed. In 2015, the Conservatives led by
David Cameron won a surprise majority and formed the first Conservative majority government since 1992. However, the 2017 snap election on Thursday 8 June
resulted in a hung parliament, and the Conservatives lost their parliamentary majority. They are reliant on the support of a Northern Irish political party, the
Democratic Unionist Party (DUP), in order to command a majority in the House of Commons through a confidence - and - supply deal. The party leader, Theresa May,
has served as both Leader of the Conservative Party and Prime Minister since 13 July 2016. It is the largest party in local government with 9,237 councillors.
The Conservative Party is one of the two major contemporary political parties in the United Kingdom, the other being its modern rival, the Labour Party.
</item 21>

<item 22>
Presbyterianism
Presbyterianism is a part of the Reformed tradition within Protestantism which traces its origins to the British Isles. Presbyterian churches derive their name
from the presbyterian form of church government, which is governed by representative assemblies of elders. Many Reformed churches are organized this way, but
the word "Presbyterian," when capitalized, is often applied uniquely to the churches that trace their roots to the Scottish and English churches that bore that
name and English political groups that formed during the English Civil War. Presbyterian theology typically emphasizes the sovereignty of God, the authority of
the Scriptures, and the necessity of grace through faith in Christ. Presbyterian church government was ensured in Scotland by the Acts of Union in 1707 which
created the kingdom of Great Britain. In fact, most Presbyterians found in England can trace a Scottish connection, and the Presbyterian denomination was also
taken to North America mostly by Scots and Scots-Irish immigrants. The Presbyterian denominations in Scotland hold to the theology of John Calvin and his
immediate successors, although there are a range of theological views within contemporary Presbyterianism.
</item 22>

<item 23>
Political party
At the same time, the political party reached its modern form, with a membership disciplined through the use of a party whip and the implementation of efficient
structures of control. The Home Rule League Party, campaigning for Home Rule for Ireland in the British Parliament was fundamentally changed by the great Irish
political leader Charles Stewart Parnell in the 1880s. In 1882, he changed his party's name to the Irish Parliamentary Party and created a well-organized grass
roots structure, introducing membership to replace "ad hoc" informal groupings. He created a new selection procedure to ensure the professional selection of
party candidates committed to taking their seats, and in 1884 he imposed a firm 'party pledge' which obliged MPs to vote as a bloc in parliament on all
occasions. The creation of a strict party whip and a formal party structure was unique at the time. His party's efficient structure and control contrasted with
the loose rules and flexible informality found in the main British parties; – they soon came to model themselves on the Parnellite model.
</item 23>

<item 24>
Scottish Parliament
Much of the work of the Scottish Parliament is done in committee. The role of committees is stronger in the Scottish Parliament than in other parliamentary
systems, partly as a means of strengthening the role of backbenchers in their scrutiny of the government and partly to compensate for the fact that there is no
revising chamber. The principal role of committees in the Scottish Parliament is to take evidence from witnesses, conduct inquiries and scrutinise legislation.
Committee meetings take place on Tuesday, Wednesday and Thursday morning when Parliament is sitting. Committees can also meet at other locations throughout
Scotland.
</item 24>

<item 25>
Scottish Parliament
The party, or parties, that hold the majority of seats in the Parliament forms the Scottish Government. In contrast to many other parliamentary systems,
Parliament elects a First Minister from a number of candidates at the beginning of each parliamentary term (after a general election). Any member can put their
name forward to be First Minister, and a vote is taken by all members of Parliament. Normally, the leader of the largest party is returned as First Minister,
and head of the Scottish Government. Theoretically, Parliament also elects the Scottish Ministers who form the government of Scotland and sit in the Scottish
cabinet, but such ministers are, in practice, appointed to their roles by the First Minister. Junior ministers, who do not attend cabinet, are also appointed to
assist Scottish ministers in their departments. Most ministers and their juniors are drawn from amongst the elected MSPs, with the exception of Scotland's Chief
Law Officers: the Lord Advocate and the Solicitor General. Whilst the First Minister chooses the ministers – and may decide to remove them at any time – the
formal appointment or dismissal is made by the Sovereign.
</item 25>

<item 26>
Lord Borthwick
Alexander Nisbet relates that "the first of this ancient and noble family came from Hungary to Scotland, in the retinue of Queen Margaret, in the reign of
Malcolm Canmore, "anno Domini" 1057. A Thomas de Borthwick is mentioned in a charter of Sir Robert Lauder of Quarrelwood, in the reign of King Alexander II."
</item 26>

<item 27>
Kindergarten
Some nurseries are attached to state infant or primary schools, but many are provided by the private sector. The Scottish government provides funding so that
all children from the age of three until they start compulsory school can attend five sessions per week of two and a half hours each, either in state-run or
private nurseries. Working parents can also receive from their employers childcare worth £55 per week free of income tax, which is typically enough to pay for
one or two days per week.
</item 27>

<item 28>
King James Version
In May 1601, King James VI of Scotland attended the General Assembly of the Church of Scotland at St Columba's Church in Burntisland, Fife, at which proposals
were put forward for a new translation of the Bible into English. Two years later, he ascended to the throne of England as King James I of England.
</item 28>

<item 29>
Norfolk Island
Sixty-two percent of islanders are Christians. After the death of the first chaplain Rev G. H. Nobbs in 1884, a Methodist church was formed and in 1891 a
Seventh-day Adventist congregation led by one of Nobbs' sons. Some unhappiness with G. H. Nobbs, the more organised and formal ritual of the Church of England
service arising from the influence of the Melanesian Mission, decline in spirituality, the influence of visiting American whalers, literature sent by Christians
overseas impressed by the Pitcairn story, and the adoption of Seventh-day Adventism by the descendants of the mutineers still on Pitcairn, all contributed to
these developments. The Roman Catholic Church began work in 1957 and in the late 1990s a group left the former Methodist (then Uniting Church) and formed a
charismatic fellowship. In 2011, 34 percent of the ordinary residents identified as Anglican, 13 percent as Uniting Church, 12 percent as Roman Catholic and
three percent as Seventh-day Adventist. Nine percent were from other religions. Twenty four percent had no religion, and seven percent did not indicate a
religion.
</item 29>

<item 30>
Presbyterianism
The roots of Presbyterianism lie in the European Reformation of the 16th century; the example of John Calvin's Geneva being particularly influential. Most
Reformed churches which trace their history back to Scotland are either presbyterian or congregationalist in government. In the twentieth century, some
Presbyterians played an important role in the ecumenical movement, including the World Council of Churches. Many Presbyterian denominations have found ways of
working together with other Reformed denominations and Christians of other traditions, especially in the World Communion of Reformed Churches. Some Presbyterian
churches have entered into unions with other churches, such as Congregationalists, Lutherans, Anglicans, and Methodists. Presbyterians in the United States came
largely from Scotch-Irish immigrants communities, and also from New England Yankee communities that had originally been Congregational but changed because of an
agreed-upon "Plan of Union of 1801" for frontier areas.
</item 30>

<item 31>
Scotland national rugby union team
``Flower of Scotland ''has been used since 1990 as Scotland's unofficial national anthem. It was written by Roy Williamson of The Corries in 1967, and adopted
by the SRU to replace`` God Save the Queen''. In the first year of using ``Flower of Scotland ''as an anthem, Scotland walked onto the pitch at the beginning of
the Five Nations Championship deciding match against England. This combination was explosive and Scotland went on to beat England 13 -- 7 and win the Five
Nations Championship with a Grand Slam.
</item 31>

<item 32>
Hung parliament
Since the elections of 1929, there have been three general elections that resulted in hung parliaments in the UK.  The first was the election in February 1974,
and the ensuing parliament lasted only until October. The second was the May 2010 election, the result of which was a hung parliament with the Conservative
party as the largest single party. The results for the 3 main parties were: Conservatives 306, Labour 258, Liberal Democrats 57. The third one resulted from the
snap election held in June 2017 that had been called for by Theresa May in order to strengthen her majority heading into Brexit negotiations later in 2017.
However, this election backfired on May and her Conservative Party, resulting in a hung parliament after the snap election.The formation of the coalition
resulting from the 2010 election led to the Fixed-term Parliaments Act 2011, which instituted fixed five-year Parliaments and transferred the power to call
early elections from the Prime Minister to Parliament itself.
</item 32>

<item 33>
Royal Edinburgh Military Tattoo
The first public military tattoo in Edinburgh was entitled ``Something About a Soldier ''and took place at the Ross Bandstand, Princes Street Gardens, in 1949.
The first official Edinburgh Military Tattoo was held in 1950 with eight items in the programme. It drew some 6,000 spectators seated in simple bench and
scaffold structures around the north, south, and east sides of the Edinburgh Castle esplanade. In 1952, the capacity of the stands was increased to accommodate
a nightly audience of 7,700, allowing 160,000 to watch the multiple live performances.
</item 33>

<item 34>
Scottish Parliament
The election produced a majority SNP government, making this the first time in the Scottish Parliament where a party has commanded a parliamentary majority. The
SNP took 16 seats from Labour, with many of their key figures not returned to parliament, although Labour leader Iain Gray retained East Lothian by 151 votes.
The SNP took a further eight seats from the Liberal Democrats and one seat from the Conservatives. The SNP overall majority meant that there was sufficient
support in the Scottish Parliament to hold a referendum on Scottish independence.
</item 34>

<item 35>
Government Statistical Service
The Government Statistical Service (GSS) is the community of all civil servants who work in the collection, production and communication of UK official
statistics. It includes not only statisticians, but also economists, social researchers, IT professionals, and secretarial and clerical staff. Members of the
GSS work in the Office for National Statistics, most UK Government departments, and the devolved administrations. The GSS publishes around 2,000 sets of
statistics each year, as well as providing professional advice and
</item 35>

<item 36>
Presbyterianism
Presbyterian history is part of the history of Christianity, but the beginning of Presbyterianism as a distinct movement occurred during the 16th - century
Protestant Reformation. As the Catholic Church resisted the reformers, several different theological movements splintered from the Church and bore different
denominations. Presbyterianism was especially influenced by the French theologian John Calvin, who is credited with the development of Reformed theology, and
the work of John Knox, a Scotsman and a Roman Catholic Priest, who studied with Calvin in Geneva, Switzerland. He brought back Reformed teachings to Scotland.
The Presbyterian church traces its ancestry back primarily to England and Scotland. In August 1560 the Parliament of Scotland adopted the Scots Confession as
the creed of the Scottish Kingdom. In December 1560, the First Book of Discipline was published, outlining important doctrinal issues but also establishing
regulations for church government, including the creation of ten ecclesiastical districts with appointed superintendents which later became known as
presbyteries.
</item 36>

<item 37>
Galashiels Baptist Church
Galashiels Baptist Church is located in the town of Galashiels, in the heart of the Scottish Borders. It was founded in 1804 and is affiliated to the Baptist
Union of Scotland.
</item 37>

<item 38>
Cork (city)
While local government in Ireland has limited powers in comparison with other countries, the council has responsibility for planning, roads, sanitation,
libraries, street lighting, parks, and a number of other important functions. Cork City Council has 31 elected members representing six electoral wards. The
members are affiliated to the following political parties: Fine Gael (5 members), Fianna Fáil (10 members), Sinn Féin (8 members), Anti-Austerity Alliance (3
members), Workers' Party (1 member), Independents (4 members). Certain councillors are co-opted to represent the city at the South-West Regional Authority. A
new Lord Mayor of Cork is chosen in a vote by the elected members of the council under a D'Hondt system count.
</item 38>

<item 39>
Political party
The UK political system, while technically a multi-party system, has functioned generally as a two-party (sometimes called a "two-and-a-half party") system;
since the 1920s the two largest political parties have been the Conservative Party and the Labour Party. Before the Labour Party rose in British politics the
Liberal Party was the other major political party along with the Conservatives. Though coalition and minority governments have been an occasional feature of
parliamentary politics, the first-past-the-post electoral system used for general elections tends to maintain the dominance of these two parties, though each
has in the past century relied upon a third party to deliver a working majority in Parliament. (A plurality voting system usually leads to a two-party system, a
relationship described by Maurice Duverger and known as Duverger's Law.) There are also numerous other parties that hold or have held a number of seats in
Parliament.
</item 39>

<item 40>
Westminster Abbey
King Edward's Chair (or St Edward's Chair), the throne on which English and British sovereigns have been seated at the moment of coronation, is housed within
the abbey and has been used at every coronation since 1308. From 1301 to 1996 (except for a short time in 1950 when it was temporarily stolen by Scottish
nationalists), the chair also housed the Stone of Scone upon which the kings of Scots are crowned. Although the Stone is now kept in Scotland, in Edinburgh
Castle, at future coronations it is intended that the Stone will be returned to St Edward's Chair for use during the coronation ceremony.[citation needed]
</item 40>

<item 41>
Scottish Parliament
The debating chamber of the Scottish Parliament has seating arranged in a hemicycle, which reflects the desire to encourage consensus amongst elected members.
There are 131 seats in the debating chamber. Of the total 131 seats, 129 are occupied by the Parliament's elected MSPs and 2 are seats for the Scottish Law
Officers – the Lord Advocate and the Solicitor General for Scotland, who are not elected members of the Parliament but are members of the Scottish Government.
As such the Law Officers may attend and speak in the plenary meetings of the Parliament but, as they are not elected MSPs, cannot vote. Members are able to sit
anywhere in the debating chamber, but typically sit in their party groupings. The First Minister, Scottish cabinet ministers and Law officers sit in the front
row, in the middle section of the chamber. The largest party in the Parliament sits in the middle of the semicircle, with opposing parties on either side. The
Presiding Officer, parliamentary clerks and officials sit opposite members at the front of the debating chamber.
</item 41>

<item 42>
Scottish Parliament
Committees comprise a small number of MSPs, with membership reflecting the balance of parties across Parliament. There are different committees with their
functions set out in different ways. Mandatory Committees are committees which are set down under the Scottish Parliament's standing orders, which govern their
remits and proceedings. The current Mandatory Committees in the fourth Session of the Scottish Parliament are: Public Audit; Equal Opportunities; European and
External Relations; Finance; Public Petitions; Standards, Procedures and Public Appointments; and Delegated Powers and Law Reform.
</item 42>

<item 43>
Plymouth
58.1% of the population described themselves in the 2011 census return as being at least nominally Christian and 0.8% as Muslim with all other religions
represented by less than 0.5% each. The portion of people without a religion is 32.9%; above the national average of 24.7%. 7.1% did not state their religious
belief. Since the 2001 Census, the number of Christians and Jews has decreased (-16% and -7% respectively), while all other religions have increased and
non-religious people have almost doubled in number.
</item 43>

<item 44>
Presbyterianism
Following the restoration of the monarchy in 1660, Charles II, despite the initial support that he received from the Covenanters, reinstated an episcopal form
of government on the church.
</item 44>

<item 45>
Saint Helena
There are fifteen seats in the Legislative Council of Saint Helena, a unicameral legislature, in addition to a Speaker and a Deputy Speaker. Twelve of the
fifteen members are elected in elections held every four years. The three ex officio members are the Chief Secretary, Financial Secretary and Attorney General.
The Executive Council is presided over by the Governor, and consists of three ex officio officers and five elected members of the Legislative Council appointed
by the Governor. There is no elected Chief Minister, and the Governor acts as the head of government. In January 2013 it was proposed that the Executive Council
would be led by a "Chief Councillor" who would be elected by the members of the Legislative Council and would nominate the other members of the Executive
Council. These proposals were put to a referendum on 23 March 2013 where they were defeated by 158 votes to 42 on a 10% turnout.
</item 45>

<item 46>
Westminster Abbey
Westminster Abbey is a collegiate church governed by the Dean and Chapter of Westminster, as established by Royal charter of Queen Elizabeth I in 1560, which
created it as the Collegiate Church of St Peter Westminster and a Royal Peculiar under the personal jurisdiction of the Sovereign. The members of the Chapter
are the Dean and four canons residentiary, assisted by the Receiver General and Chapter Clerk. One of the canons is also Rector of St Margaret's Church,
Westminster, and often holds also the post of Chaplain to the Speaker of the House of Commons.
</item 46>

<item 47>
Scottish Parliament
Several procedures enable the Scottish Parliament to scrutinise the Government. The First Minister or members of the cabinet can deliver statements to
Parliament upon which MSPs are invited to question. For example, at the beginning of each parliamentary year, the First Minister delivers a statement to the
chamber setting out the Government's legislative programme for the forthcoming year. After the statement has been delivered, the leaders of the opposition
parties and other MSPs question the First Minister on issues related to the substance of the statement.
</item 47>

<item 48>
Religion in the United States
The Catholic Church, 68,202,492 members The Southern Baptist Convention, 16,136,044 members The United Methodist Church, 7,679,850 members The Church of Jesus
Christ of Latter - day Saints, 6,157,238 members The Church of God in Christ, 5,499,875 members
</item 48>

<item 49>
Scottish Parliament
Reserved matters are subjects that are outside the legislative competence of the Scotland Parliament. The Scottish Parliament is unable to legislate on such
issues that are reserved to, and dealt with at, Westminster (and where Ministerial functions usually lie with UK Government ministers). These include abortion,
broadcasting policy, civil service, common markets for UK goods and services, constitution, electricity, coal, oil, gas, nuclear energy, defence and national
security, drug policy, employment, foreign policy and relations with Europe, most aspects of transport safety and regulation, National Lottery, protection of
borders, social security and stability of UK's fiscal, economic and monetary system.
</item 49>

<item 50>
Norfolk Island
Twenty four percent had no religion, and seven percent did not indicate a religion. Typical ordinary congregations in any church do not exceed 30 local
residents as of 2010[update]. The three older denominations have good facilities. Ministers are usually short-term visitors.
</item 50>
=== END ITEM id=6bb67f73f6604f71 ===

=== ITEM id=8fb0b28128f3c041 ===
Gold sentences and facts:
Sentence 0: USB was designed to standardize the connection of computer peripherals (including keyboards, pointing devices, digital cameras, printers, portable media players, disk drives and network adapters) to personal computers, both to communicate and to supply electric power. It has become commonplace on other devices, such as smartphones, PDAs and video game consoles. USB has effectively replaced a variety of earlier interfaces, such as serial and parallel ports, as well as separate power chargers for portable devices.
  Fact 0.0: USB was designed to standardize the connection of computer peripherals to personal computers.
  Fact 0.1: USB was designed to standardize the connection of computer peripherals, including keyboards, pointing devices, digital cameras, printers, portable media players, disk drives and network adapters, to personal computers.
  Fact 0.2: USB was designed to both communicate with and supply electric power to computer peripherals.
  Fact 0.3: USB has become commonplace on other devices, such as smartphones, PDAs and video game consoles.
  Fact 0.4: USB has effectively replaced a variety of earlier interfaces, such as serial and parallel ports.
  Fact 0.5: USB has effectively replaced separate power chargers for portable devices.
Sentence 1: A unit load is defined as 100 mA in USB 1.x and 2.0, and 150 mA in USB 3.0. A device may draw a maximum of five unit loads from a port in USB 1.x and 2.0 (500 mA), or six unit loads in USB 3.0 (900 mA). There are two types of devices: low-power and high-power. A low-power device (such as a USB HID) draws at most one-unit load, with minimum operating voltage of 4.4 V in USB 2.0, and 4 V in USB 3.0. A high-power device draws, at most, the maximum number of unit loads the standard permits. Every device functions initially as low-power (including high-power functions during their low-power enumeration phases), but may request high-power, and get it if available on the providing bus.
  Fact 1.0: A unit load is defined as 100 mA in USB 1.x and 2.0.
  Fact 1.1: A unit load is defined as 150 mA in USB 3.0.
  Fact 1.2: A device may draw a maximum of five unit loads from a port in USB 1.x and 2.0 (500 mA).
  Fact 1.3: A device may draw a maximum of six unit loads from a port in USB 3.0 (900 mA).
  Fact 1.4: There are two types of devices: low-power and high-power.
  Fact 1.5: A low-power device (such as a USB HID) draws at most one unit load.
  Fact 1.6: A low-power device has a minimum operating voltage of 4.4 V in USB 2.0.
  Fact 1.7: A low-power device has a minimum operating voltage of 4 V in USB 3.0.
  Fact 1.8: A high-power device draws at most the maximum number of unit loads the standard permits.
  Fact 1.9: Every device functions initially as low-power, including high-power functions during their low-power enumeration phases.
  Fact 1.10: A device may request high-power and get it if available on the providing bus.

Retrieved items:
<item 1>
USB
The design architecture of USB is asymmetrical in its topology, consisting of a host, a multitude of downstream USB ports, and multiple peripheral devices
connected in a tiered-star topology. Additional USB hubs may be included in the tiers, allowing branching into a tree structure with up to five tier levels. A
USB host may implement multiple host controllers and each host controller may provide one or more USB ports. Up to 127 devices, including hub devices if
present, may be connected to a single host controller. USB devices are linked in series through hubs. One hub—built into the host controller—is the root hub.
</item 1>

<item 2>
USB
On Dell and Toshiba laptops, the port is marked with the standard USB symbol with an added lightning bolt icon on the right side. Dell calls this feature
PowerShare, while Toshiba calls it USB Sleep-and-Charge. On Acer Inc. and Packard Bell laptops, sleep-and-charge USB ports are marked with a non-standard symbol
(the letters USB over a drawing of a battery); the feature is simply called Power-off USB. On some laptops such as Dell and Apple MacBook models, it is possible
to plug a device in, close the laptop (putting it into sleep mode) and have the device continue to charge.[citation needed]
</item 2>

<item 3>
USB
USB was designed to standardize the connection of computer peripherals (including keyboards, pointing devices, digital cameras, printers, portable media
players, disk drives and network adapters) to personal computers, both to communicate and to supply electric power. It has become commonplace on other devices,
such as smartphones, PDAs and video game consoles. USB has effectively replaced a variety of earlier interfaces, such as serial and parallel ports, as well as
separate power chargers for portable devices.
</item 3>

<item 4>
USB flash drive
USB flash drives use the USB mass storage device class standard, supported natively by modern operating systems such as Windows, Linux, macOS and other Unix -
like systems, as well as many BIOS boot ROMs. USB drives with USB 2.0 support can store more data and transfer faster than much larger optical disc drives like
CD - RW or DVD - RW drives and can be read by many other systems such as the Xbox 360, PlayStation 3, DVD players, automobile entertainment systems, and in a
number of handheld devices such as smartphones and tablet computers, though the electronically similar SD card is better suited for those devices.
</item 4>

<item 5>
USB
A unit load is defined as 100 mA in USB 1.x and 2.0, and 150 mA in USB 3.0. A device may draw a maximum of five unit loads from a port in USB 1.x and 2.0 (500
mA), or six unit loads in USB 3.0 (900 mA). There are two types of devices: low-power and high-power. A low-power device (such as a USB HID) draws at most
one-unit load, with minimum operating voltage of 4.4 V in USB 2.0, and 4 V in USB 3.0. A high-power device draws, at most, the maximum number of unit loads the
standard permits. Every device functions initially as low-power (including high-power functions during their low-power enumeration phases), but may request
high-power, and get it if available on the providing bus.
</item 5>

<item 6>
USB
A group of seven companies began the development of USB in 1994: Compaq, DEC, IBM, Intel, Microsoft, NEC, and Nortel. The goal was to make it fundamentally
easier to connect external devices to PCs by replacing the multitude of connectors at the back of PCs, addressing the usability issues of existing interfaces,
and simplifying software configuration of all devices connected to USB, as well as permitting greater data rates for external devices. A team including Ajay
Bhatt worked on the standard at Intel; the first integrated circuits supporting USB were produced by Intel in 1995.
</item 6>

<item 7>
USB
Some non-standard USB devices use the 5 V power supply without participating in a proper USB network, which negotiates power draw with the host interface. These
are usually called USB decorations.[citation needed] Examples include USB-powered keyboard lights, fans, mug coolers and heaters, battery chargers, miniature
vacuum cleaners, and even miniature lava lamps. In most cases, these items contain no digital circuitry, and thus are not standard compliant USB devices. This
may cause problems with some computers, such as drawing too much current and damaging circuitry. Prior to the Battery Charging Specification, the USB
specification required that devices connect in a low-power mode (100 mA maximum) and communicate their current requirements to the host, which then permits the
device to switch into high-power mode.
</item 7>

<item 8>
NEMA connector
NEMA connectors are power plugs and receptacles used for AC mains electricity in North America and other countries that use the standards set by the US National
Electrical Manufacturers Association. NEMA wiring devices are made in current ratings from 15 to 60 amperes (A), with voltage ratings from 125 to 600 volts (V).
Different combinations of contact blade widths, shapes, orientation, and dimensions create non-interchangeable connectors that are unique for each combination
of voltage, electric current carrying capacity, and grounding system.
</item 8>

<item 9>
USB
USB mice and keyboards can usually be used with older computers that have PS/2 connectors with the aid of a small USB-to-PS/2 adapter. For mice and keyboards
with dual-protocol support, an adaptor that contains no logic circuitry may be used: the hardware in the USB keyboard or mouse is designed to detect whether it
is connected to a USB or PS/2 port, and communicate using the appropriate protocol. Converters also exist that connect PS/2 keyboards and mice (usually one of
each) to a USB port. These devices present two HID endpoints to the system and use a microcontroller to perform bidirectional data translation between the two
standards.
</item 9>

<item 10>
USB
Though most computers since mid-2004 can boot from USB mass storage devices, USB is not intended as a primary bus for a computer's internal storage. Buses such
as Parallel ATA (PATA or IDE), Serial ATA (SATA), or SCSI fulfill that role in PC class computers. However, USB has one important advantage, in that it is
possible to install and remove devices without rebooting the computer (hot-swapping), making it useful for mobile peripherals, including drives of various kinds
(given SATA or SCSI devices may or may not support hot-swapping).
</item 10>

<item 11>
USB
The micro plug design is rated for at least 10,000 connect-disconnect cycles, which is more than the mini plug design. The micro connector is also designed to
reduce the mechanical wear on the device; instead the easier-to-replace cable is designed to bear the mechanical wear of connection and disconnection. The
Universal Serial Bus Micro-USB Cables and Connectors Specification details the mechanical characteristics of micro-A plugs, micro-AB receptacles (which accept
both micro-A and micro-B plugs), and micro-B plugs and receptacles, along with a standard-A receptacle to micro-A plug adapter.
</item 11>

<item 12>
USB
In general, USB cables have only plugs on their ends, while hosts and devices have only receptacles. Hosts almost universally have Type-A receptacles, while
devices have one or another Type-B variety. Type-A plugs mate only with Type-A receptacles, and the same applies to their Type-B counterparts; they are
deliberately physically incompatible. However, an extension to the USB standard specification called USB On-The-Go (OTG) allows a single port to act as either a
host or a device, which is selectable by the end of the cable that plugs into the receptacle on the OTG-enabled unit. Even after the cable is hooked up and the
units are communicating, the two units may "swap" ends under program control. This capability is meant for units such as PDAs in which the USB link might
connect to a PC's host port as a device in one instance, yet connect as a host itself to a keyboard and mouse device in another instance.
</item 12>

<item 13>
USB
USB 2.0 provides for a maximum cable length of 5 meters for devices running at Hi Speed (480 Mbit/s). The primary reason for this limit is the maximum allowed
round-trip delay of about 1.5 μs. If USB host commands are unanswered by the USB device within the allowed time, the host considers the command lost. When
adding USB device response time, delays from the maximum number of hubs added to the delays from connecting cables, the maximum acceptable delay per cable
amounts to 26 ns. The USB 2.0 specification requires that cable delay be less than 5.2 ns per meter (192 000 km/s, which is close to the maximum achievable
transmission speed for standard copper wire).
</item 13>

<item 14>
USB
Firstly conceived and still used today for optical storage devices (CD-RW drives, DVD drives, etc.), several manufacturers offer external portable USB hard disk
drives, or empty enclosures for disk drives. These offer performance comparable to internal drives, limited by the current number and types of attached USB
devices, and by the upper limit of the USB interface (in practice about 30 MB/s for USB 2.0 and potentially 400 MB/s or more for USB 3.0). These external drives
typically include a "translating device" that bridges between a drive's interface to a USB interface port. Functionally, the drive appears to the user much like
an internal drive. Other competing standards for external drive connectivity include eSATA, ExpressCard, FireWire (IEEE 1394), and most recently Thunderbolt.
</item 14>

<item 15>
USB
When a USB device is first connected to a USB host, the USB device enumeration process is started. The enumeration starts by sending a reset signal to the USB
device. The data rate of the USB device is determined during the reset signaling. After reset, the USB device's information is read by the host and the device
is assigned a unique 7-bit address. If the device is supported by the host, the device drivers needed for communicating with the device are loaded and the
device is set to a configured state. If the USB host is restarted, the enumeration process is repeated for all connected devices.
</item 15>

<item 16>
USB
These and other differences reflect the differing design goals of the two buses: USB was designed for simplicity and low cost, while FireWire was designed for
high performance, particularly in time-sensitive applications such as audio and video. Although similar in theoretical maximum transfer rate, FireWire 400 is
faster than USB 2.0 Hi-Bandwidth in real-use, especially in high-bandwidth use such as external hard-drives. The newer FireWire 800 standard is twice as fast as
FireWire 400 and faster than USB 2.0 Hi-Bandwidth both theoretically and practically. However, Firewire's speed advantages rely on low-level techniques such as
direct memory access (DMA), which in turn have created opportunities for security exploits such as the DMA attack.
</item 16>

<item 17>
USB
The original USB 1.0 specification, which was introduced in January 1996, defined data transfer rates of 1.5 Mbit/s "Low Speed" and 12 Mbit/s "Full Speed".
Microsoft Windows 95, OSR 2.1 provided OEM support for the devices. The first widely used version of USB was 1.1, which was released in September 1998. The 12
Mbit/s data rate was intended for higher-speed devices such as disk drives, and the lower 1.5 Mbit/s rate for low data rate devices such as joysticks. Apple
Inc.'s iMac was the first mainstream product with USB and the iMac's success popularized USB itself. Following Apple's design decision to remove all legacy
ports from the iMac, many PC manufacturers began building legacy-free PCs, which led to the broader PC market using USB as a standard.
</item 17>

<item 18>
USB
Various connectors have been used for smaller devices such as digital cameras, smartphones, and tablet computers. These include the now-deprecated (i.e.
de-certified but standardized) mini-A and mini-AB connectors; mini-B connectors are still supported, but are not OTG-compliant (On The Go, used in mobile
devices). The mini-B USB connector was standard for transferring data to and from the early smartphones and PDAs. Both mini-A and mini-B plugs are approximately
3 by 7 mm; the mini-A connector and the mini-AB receptacle connector were deprecated on 23 May 2007.
</item 18>

<item 19>
USB
The IEEE 802.3af Power over Ethernet (PoE) standard specifies a more elaborate power negotiation scheme than powered USB. It operates at 48 V DC and can supply
more power (up to 12.95 W, PoE+ 25.5 W) over a cable up to 100 meters compared to USB 2.0, which provides 2.5 W with a maximum cable length of 5 meters. This
has made PoE popular for VoIP telephones, security cameras, wireless access points and other networked devices within buildings. However, USB is cheaper than
PoE provided that the distance is short, and power demand is low.
</item 19>

<item 20>
USB
USB device communication is based on pipes (logical channels). A pipe is a connection from the host controller to a logical entity, found on a device, and named
an endpoint. Because pipes correspond 1-to-1 to endpoints, the terms are sometimes used interchangeably. A USB device could have up to 32 endpoints (16 IN, 16
OUT), though it's rare to have so many. An endpoint is defined and numbered by the device during initialization (the period after physical connection called
"enumeration") and so is relatively permanent, whereas a pipe may be opened and closed.
</item 20>
=== END ITEM id=8fb0b28128f3c041 ===

=== ITEM id=2847ae91c25717a7 ===
Gold sentences and facts:
Sentence 0: Following the death of Pope Pius XII on 9 October 1958, Roncalli watched the live funeral on his last full day in Venice on 11 October. His journal was specifically concerned with the funeral and the abused state of the late pontiff's corpse. Roncalli left Venice for the conclave in Rome well aware that he was papabile,[b] and after eleven ballots, was elected to succeed the late Pius XII, so it came as no surprise to him, though he had arrived at the Vatican with a return train ticket to Venice.[citation needed]
  Fact 0.0: Pope Pius XII died on 9 October 1958.
  Fact 0.1: Roncalli watched the live funeral on his last full day in Venice, 11 October.
  Fact 0.2: Roncalli's journal was specifically concerned with the funeral.
  Fact 0.3: Roncalli's journal was specifically concerned with the abused state of the late pontiff's corpse.
  Fact 0.4: Roncalli left Venice for the conclave in Rome well aware that he was papabile.
  Fact 0.5: Roncalli was elected pope after eleven ballots.
  Fact 0.6: Roncalli was elected to succeed the late Pius XII.
  Fact 0.7: Roncalli's election came as no surprise to him.
  Fact 0.8: Roncalli had arrived at the Vatican with a return train ticket to Venice.
Sentence 1: The Martyrdom of Saint Lawrence is a 1558 painting by Titian, now in the church of I Gesuiti in Venice. It so impressed Philip II of Spain that he commissioned a second version in 1567 for the basilica at El Escorial.
  Fact 1.0: The Martyrdom of Saint Lawrence is a painting by Titian.
  Fact 1.1: The Martyrdom of Saint Lawrence is a painting from 1558.
  Fact 1.2: The Martyrdom of Saint Lawrence is now in the church of I Gesuiti in Venice.
  Fact 1.3: The Martyrdom of Saint Lawrence impressed Philip II of Spain.
  Fact 1.4: Philip II of Spain commissioned a second version of The Martyrdom of Saint Lawrence.
  Fact 1.5: Philip II commissioned the second version in 1567.
  Fact 1.6: The second version was made for the basilica at El Escorial.
Sentence 2: Venus with a Mirror (about 1555) is a painting by Titian, now in the National Gallery of Art in Washington, DC, and it is considered to be one of the collection's highlights.
  Fact 2.0: Venus with a Mirror is a painting by Titian.
  Fact 2.1: Venus with a Mirror dates from about 1555.
  Fact 2.2: Venus with a Mirror is now in the National Gallery of Art in Washington, DC.
  Fact 2.3: Venus with a Mirror is considered one of the collection's highlights.

Retrieved items:
<item 1>
Roncalli High School (Indiana)
Roncalli High School is a Catholic high school located in Indianapolis, Indiana. It is located on the south side of Indianapolis and run by the Roman Catholic
Archdiocese of Indianapolis. Roncalli is named for Pope John XXIII, Angelo Giuseppe Roncalli.
</item 1>

<item 2>
Venus with a Mirror
Venus with a Mirror (about 1555) is a painting by Titian, now in the National Gallery of Art in Washington, DC, and it is considered to be one of the
collection's highlights.
</item 2>

<item 3>
Pope John XXIII
In February 1939, he received news from his sisters that his mother was dying. On 10 February 1939, Pope Pius XI died. Roncalli was unable to see his mother for
the end as the death of a pontiff meant that he would have to stay at his post until the election of a new pontiff. Unfortunately, she died on 20 February 1939,
during the nine days of mourning for the late Pius XI. He was sent a letter by Cardinal Eugenio Pacelli, and Roncalli later recalled that it was probably the
last letter Pacelli sent until his election as Pope Pius XII on 2 March 1939. Roncalli expressed happiness that Pacelli was elected, and, on radio, listened to
the coronation of the new pontiff.
</item 3>

<item 4>
Pope Paul VI
Upon his election to the papacy, Montini took the pontifical name Paul VI (the first to take the name "Paul" since 1605) to indicate a renewed worldwide mission
to spread the message of Christ, following the example of Apostle St. Paul.[citation needed] He re-convened the Second Vatican Council, which was automatically
closed with the death of John XXIII, and gave it priority and direction. After the council had concluded its work, Paul VI took charge of the interpretation and
implementation of its mandates, often walking a thin line between the conflicting expectations of various groups within Catholicism. The magnitude and depth of
the reforms affecting all fields of Church life during his pontificate exceeded similar reform policies of his predecessors and successors. Paul VI was a Marian
devotee, speaking repeatedly to Marian congresses and mariological meetings, visiting Marian shrines and issuing three Marian encyclicals. Following his famous
predecessor Saint Ambrose of Milan, he named Mary as the Mother of the Church during the Second Vatican Council. Paul VI sought dialogue with the world, with
other Christians, other religions, and atheists, excluding nobody.
</item 4>

<item 5>
Alessandro Zezzos
He sent to Paris in 1877-1878, the paintings: "Pigeons of St Mark", "El-Mazrama" (Mouchoir of the Sultan), "Los Saltimbanques", and "A venetian - A Daughter of
the People".
</item 5>

<item 6>
Alessandro Zezzos
He studied under Giacomo Favretto, Alessandro Milesi, and Luigi Nono at the Academy of Fine Arts in his native Venice. In 1873, he exhibited in Venice: "Né
sposo né figlio" and "Scena famigliare". In 1877 at Paris, "Les saltimbanques" and "Les pingeons de Saint Marc". He was active as a painter in Venice. Among his
watercolors are "Le rondini", exhibited at 1880 at Turin; "Una calle", exhibited at the 1891 Mostra Triennale of the Brera Academy. In 1881 at Milan, displayed
the paintings: "Mercante di ventagli"; "At the Predica", "Half-figure of a Girl"; and "Popolana". In 1883 in Rome, exhibited: "The Lovers". He painted "Love
Letter", "Una fuga nel 1700"; and "The Dockside of San Marco".
</item 6>

<item 7>
The Feast in the House of Levi
The Feast in the House of Levi or Christ in the House of Levi is a 1573 painting by Italian painter Paolo Veronese and one of the largest canvases of the 16th
century, measuring . It is now in the Gallerie dell'Accademia in Venice. It was painted by Veronese for the rear wall of the refectory of the Basilica di Santi
Giovanni e Paolo, a Dominican friary, as a "Last Supper", to replace an earlier work by Titian destroyed in the fire of 1571.
</item 7>

<item 8>
Rondanini Pietà
The Rondanini Pietà is a marble sculpture that Michelangelo worked on from 1552 until the last days of his life, in 1564. Several sources indicate that there
were actually three versions, with this one being the last. The name Rondanini refers to the fact that the sculpture stood for centuries in the courtyard at the
Palazzo Rondanini in Rome. Certain sources point out that biographer Giorgio Vasari had referred to this Pietà in 1550, suggesting that the first version may
already have been underway at that time. The work is now in the Museum of Rondanini Pietà of Sforza Castle in Milan.
</item 8>

<item 9>
Pope John XXIII
Following the death of Pope Pius XII on 9 October 1958, Roncalli watched the live funeral on his last full day in Venice on 11 October. His journal was
specifically concerned with the funeral and the abused state of the late pontiff's corpse. Roncalli left Venice for the conclave in Rome well aware that he was
papabile,[b] and after eleven ballots, was elected to succeed the late Pius XII, so it came as no surprise to him, though he had arrived at the Vatican with a
return train ticket to Venice.[citation needed]
</item 9>

<item 10>
Ambroise-Marie Carré
Both before and after the war, he preached many sermons and participated in conferences in France and abroad (especially in the Netherlands, Switzerland, Italy,
and Belgium). He preached the Lenten sermons many times at Notre Dame de Paris, and in 1964, Paul VI called him to present spiritual exercises at the Vatican.
He was elected to the Académie française on 26 June 1975, replacing Jean Cardinal Daniélou, a post he held until his death on 15 January 2004 at Ancourt, in
France.
</item 10>
=== END ITEM id=2847ae91c25717a7 ===
