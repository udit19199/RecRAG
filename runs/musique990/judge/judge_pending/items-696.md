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

=== ITEM id=5a63bc09c948d50a ===
Gold sentences and facts:
Sentence 0: The nine musicians rehearsed and arranged for three days, sharing stories and experiences. On the fourth day the group debuted in a concert at CBC's Glenn Gould Studio. The following three days were spent in CBC Studio 211 recording their self-titled CD. Everything was recorded live off the floor, in one or two takes.
  Fact 0.0: The nine musicians rehearsed and arranged for three days.
  Fact 0.1: The nine musicians shared stories and experiences during rehearsals.
  Fact 0.2: On the fourth day the group debuted in a concert at CBC's Glenn Gould Studio.
  Fact 0.3: The following three days were spent in CBC Studio 211 recording the group's self-titled CD.
  Fact 0.4: Everything was recorded live off the floor, in one or two takes.
Sentence 1: Private CBC affiliates are not as common as they were in the past, as many such stations have been purchased either by the CBC itself or by Canwest Global or CHUM Limited, respectively becoming E! or A-Channel (later A, now CTV Two) stations. One private CBC affiliate, CHBC-TV in Kelowna, joined E! (then known as CH) on February 27, 2006. When a private CBC affiliate reaffiliates with another network, the CBC has normally added a retransmitter of its nearest O&O station to ensure that CBC service is continued. However, due to an agreement between CHBC and CFJC-TV in Kamloops, CFJC also disaffiliated from the CBC on February 27, 2006, but no retransmitters were installed in the licence area. Former private CBC affiliates CKPG-TV Prince George and CHAT-TV Medicine Hat disaffiliated on August 31, 2008 and joined E!, but the CBC announced it will not add new retransmitters to these areas. Incidentally, CFJC, CKPG and CHAT are all owned by an independent media company, Jim Pattison Group. With the closure of E! and other changes in the media landscape, several former CBC affiliates have since joined City or Global, or closed altogether.
  Fact 1.0: Private CBC affiliates are not as common as they were in the past.
  Fact 1.1: Many private CBC affiliates have been purchased by the CBC itself, by Canwest Global, or by CHUM Limited.
  Fact 1.2: Stations purchased by Canwest Global or CHUM Limited became E! or A-Channel stations, respectively.
  Fact 1.3: A-Channel later became A, and now is CTV Two.
  Fact 1.4: One private CBC affiliate, CHBC-TV in Kelowna, joined E! (then known as CH) on February 27, 2006.
  Fact 1.5: When a private CBC affiliate reaffiliates with another network, the CBC has normally added a retransmitter of its nearest O&O station.
  Fact 1.6: The retransmitter ensures CBC service is continued.
  Fact 1.7: Due to an agreement between CHBC and CFJC-TV in Kamloops, CFJC disaffiliated from the CBC on February 27, 2006.
  Fact 1.8: No retransmitters were installed in CFJC's licence area.
  Fact 1.9: Former private CBC affiliates CKPG-TV Prince George and CHAT-TV Medicine Hat disaffiliated from the CBC on August 31, 2008.
  Fact 1.10: CKPG-TV and CHAT-TV joined E! after disaffiliating from the CBC.
  Fact 1.11: The CBC announced it will not add new retransmitters to the CKPG-TV and CHAT-TV areas.
  Fact 1.12: CFJC, CKPG-TV and CHAT-TV are all owned by an independent media company, Jim Pattison Group.
  Fact 1.13: With the closure of E! and other changes in the media landscape, several former CBC affiliates have since joined City or Global.
  Fact 1.14: With the closure of E! and other changes in the media landscape, several former CBC affiliates have closed altogether.

Retrieved items:
<item 1>
Canadian Armed Forces
The RCAF and Joint Task Force (North) (JTFN) also maintain at various points throughout Canada's northern region a chain of forward operating locations, each
capable of supporting fighter operations. Elements of CF-18 squadrons periodically deploy to these airports for short training exercises or Arctic sovereignty
patrols.
</item 1>

<item 2>
CBVE-FM
Although it is a semi-satellite of CBME-FM in Montreal, most of the station's operations are in Quebec City except for master control, which is based at the
Canadian Broadcasting Centre in Toronto.
</item 2>

<item 3>
United Church of Canada
The United Church of Canada (French: Église unie du Canada) is a mainline Reformed denomination and the largest Protestant Christian denomination in Canada, and
the largest Canadian Christian denomination after the Catholic Church. In 2011, Statistics Canada reported approximately 2 million people identifying as
adherents. The United Church was founded in 1925 as a merger of four Protestant denominations with a total combined membership of about 600,000 members: the
Methodist Church, Canada, the Congregational Union of Ontario and Quebec, two - thirds of the congregations of the Presbyterian Church in Canada, and the
Association of Local Union Churches, a movement predominantly of the Canadian Prairie provinces. The Canadian Conference of the Evangelical United Brethren
Church joined the United Church of Canada on January 1, 1968.
</item 3>

<item 4>
History of the Liberal Party of Canada
The Liberals are descended from the mid-19th century Reformers who agitated for responsible government throughout British North America. These included George
Brown, Robert Baldwin, William Lyon Mackenzie and the Clear Grits in Upper Canada, Joseph Howe in Nova Scotia, and the Patriotes and Rouges in Lower Canada led
by figures such as Louis - Joseph Papineau. The Clear Grits and Parti rouge sometimes functioned as a united bloc in the legislature of the Province of Canada
beginning in 1854, and a united Liberal Party combining both English and French Canadian members was formed in 1861.
</item 4>

<item 5>
CJBC-FM
CJBC-FM is a public Canadian radio station, broadcasting at 90.3 MHz in Toronto, Ontario. A French-language station, it airs the programming of Radio-Canada's
Ici Musique network. CJBC's studios are located in the Canadian Broadcasting Centre, while its transmitter is located atop First Canadian Place in Toronto's
Financial District.
</item 5>

<item 6>
CFVS-DT
CFVS-DT (branded on-air as V Abitibi-Témiscamingue) is a French language television station affiliated with V, serving Quebec's Abitibi-Témiscamingue region
that is licensed to Val-d'Or, Quebec, Canada. It broadcasts a digital signal on UHF channel 15 (or virtual channel 25.1 via PSIP) from a transmitter near Route
Québec Lithium in La Corne, and operates a rebroadcaster in Rouyn-Noranda (CFVS-DT-1) on UHF channel 20. Both transmitters flash-cut to digital on September 1,
2011.
</item 6>

<item 7>
CIBX-FM
CIBX-FM is a radio station in Fredericton, New Brunswick, Canada, broadcasting at 106.9 FM. The station is owned by Bell Media and plays a Top 40 radio format
branded on-air as "Capital FM". (Fredericton is the capital city of the Province of New Brunswick.)
</item 7>

<item 8>
CILB-FM
CILB-FM is a Canadian radio station broadcasting a classic hits format at 103.5 FM in Lac La Biche, Alberta. The station is branded as boom 103.5 and was owned
by Newcap Broadcasting until they were bought out by Stingray Digital.
</item 8>

<item 9>
CKMX
CKMX is a Canadian radio station, broadcasting at 1060 AM in Calgary, Alberta owned by Bell Media. The station broadcasts a comedy format branded on-air as
Funny 1060AM. CKMX's studios are located on Centre Street in Eau Claire, while its transmitters are located near Southeast Calgary. At night it can be heard as
far west as Battle Ground, Washington and Snohomish, Washington.
</item 9>

<item 10>
Bank of America Home Loans
On January 11, 2008, Bank of America announced that it planned to purchase Countrywide Financial for $4.1 billion in stock. On June 5, 2008, Bank of America
Corporation announced it had received approval from the Board of Governors of the Federal Reserve System to purchase Countrywide Financial Corporation. Then, on
June 25, 2008, Countrywide announced it had received the approval of 69% of its shareholders to the planned merger with Bank of America. On July 1, 2008, Bank
of America Corporation completed its purchase of Countrywide Financial Corporation. In 1997, Countrywide had spun off Countrywide Mortgage Investment as an
independent company called IndyMac Bank. Federal regulators seized IndyMac on July 11, 2008, after a week - long bank run.
</item 10>

<item 11>
CJCW
CJCW is a Canadian radio station broadcasting at 590 AM in Sussex, New Brunswick. The station plays an adult contemporary format and is owned & operated by the
Maritime Broadcasting System. The station has been on the air since June 1975.
</item 11>

<item 12>
Celebrity Big Brother (American TV series)
Celebrity Big Brother, also known as Big Brother: Celebrity Edition, is a spin - off series of the American reality television series Big Brother. This season
aired during the winter of the 2017 -- 18 network television season on CBS and was the second U.S. Big Brother season to air outside the usual summer television
season, the first being Big Brother 9 in 2008. Julie Chen returned as host, with Allison Grodner and Rich Meehan returning as executive producers. The season
was produced by Fly on the Wall Entertainment in association with Endemol Shine North America. The season premiered on February 7, 2018.
</item 12>

<item 13>
CJRL-FM
CJRL-FM is a Canadian radio station, broadcasting at 89.5 FM in Kenora, Ontario. The station broadcasts an adult contemporary format branded as 89.5 The Lake.
</item 13>

<item 14>
Official Languages Act (Canada)
In 1969, the law was adopted with all - party support in the House of Commons. Despite this, there was not universal support for the law. The premiers of the
three Prairie provinces requested, early in 1969, that the Official Languages Bill be referred to the Supreme Court of Canada to determine its
constitutionality. They maintained, along with JT Thorson, the former president of the Exchequer Court of Canada, that the bill was outside the powers of the
Parliament of Canada. The reference to the court was never made, but the legal question was resolved in 1974, when the Supreme Court ruled, in Jones v. Attorney
General of New Brunswick, that the subject matter of the bill was within federal jurisdiction.
</item 14>

<item 15>
Hallmark Movies & Mysteries
Hallmark Movies & Mysteries Launched January 20, 2004; 14 years ago (2004 - 01 - 20) Owned by Crown Media Holdings Picture format 1080i (HDTV) (HD feed
downgraded to letterboxed 480i for SDTVs) Country United States Language English Broadcast area Nationwide Headquarters Studio City, Los Angeles, California
Formerly called Hallmark Movie Channel (2004 -- 2014) Sister channel (s) Hallmark Channel Hallmark Drama Website Official website Availability Satellite DirecTV
565 (HD) Dish Network 187 (HD / SD) 9444 (HD) Cable Available on many cable systems check local listings IPTV Verizon FiOS 739 (HD) 239 (SD) AT&T U-verse 1366
(HD) 366 (SD) Sling TV Internet Protocol television PlayStation Vue Internet Protocol television
</item 15>

<item 16>
CBC Television
Private CBC affiliates are not as common as they were in the past, as many such stations have been purchased either by the CBC itself or by Canwest Global or
CHUM Limited, respectively becoming E! or A-Channel (later A, now CTV Two) stations. One private CBC affiliate, CHBC-TV in Kelowna, joined E! (then known as CH)
on February 27, 2006. When a private CBC affiliate reaffiliates with another network, the CBC has normally added a retransmitter of its nearest O&O station to
ensure that CBC service is continued. However, due to an agreement between CHBC and CFJC-TV in Kamloops, CFJC also disaffiliated from the CBC on February 27,
2006, but no retransmitters were installed in the licence area. Former private CBC affiliates CKPG-TV Prince George and CHAT-TV Medicine Hat disaffiliated on
August 31, 2008 and joined E!, but the CBC announced it will not add new retransmitters to these areas. Incidentally, CFJC, CKPG and CHAT are all owned by an
independent media company, Jim Pattison Group.
</item 16>

<item 17>
Battle of Stoney Creek
Battle of Stoney Creek Part of the War of 1812 Battle of Stoney Creek as portrayed by C.W. Jefferys Date 6 June 1813 Location present day Stoney Creek, Ontario
Result British victory Belligerents United Kingdom United States Commanders and leaders John Vincent John Harvey John Chandler (WIA) (POW) William H. Winder
(POW) Strength 700 3,400 of which 1,328 engaged Casualties and losses 23 killed 136 wounded 52 captured 3 missing 16 killed 38 wounded 100 captured
</item 17>

<item 18>
Pierre Berton
Like his father, Pierre Berton worked in Klondike mining camps during his years as a history major at the University of British Columbia, where he also worked
on the student paper "The Ubyssey". He spent his early newspaper career in Vancouver, where at 21 he was the youngest city editor on any Canadian daily,
replacing editorial staff that had been called up during the Second World War.
</item 18>

<item 19>
Name of Canada
Until the 1950s, the term Dominion of Canada was commonly used to identify the country. As Canada acquired political authority and autonomy from the United
Kingdom, the federal government began using simply Canada on state documents. The transition away from the use of Dominion was formally reflected in 1982 with
the passage of the Canada Act, which refers only to Canada. Later that year, the national holiday was renamed from Dominion Day to Canada Day. Section 4 of the
1867 BNA Act also declares that:
</item 19>

<item 20>
Arena Football League
For the 2013 season, the league's new national broadcast partner was the CBS Sports Network. CBSSN would air 19 regular season games and two playoff games. CBS
would also air the ArenaBowl, marking the first time since 2008 that the league's finale aired on network television. Regular season CBSSN broadcast games are
usually on Saturday nights. As the games are being shown live, the start times are not uniform as with most football broadcast packages, but vary with the time
zone in which the home team is located. This means that the AFL may appear either prior to or following the CBSSN's featured Major League Lacrosse game.
</item 20>

<item 21>
Provinces and territories of Canada
The provinces and territories of Canada are the administrative divisions that are responsible for the delivery of sub-national governance within the
geographical areas of Canada under the authority of the Canadian Constitution. In the 1867 Canadian Confederation, three provinces of British North America --
New Brunswick, Nova Scotia and the Province of Canada (which, upon Confederation, was divided into Ontario and Quebec) -- were united to form a federated
colony, which eventually became a sovereign nation in the next century. Over its history, Canada's international borders have changed several times, and the
country has grown from the original four provinces to the current ten provinces and three territories. The ten provinces are Alberta, British Columbia,
Manitoba, New Brunswick, Newfoundland and Labrador, Nova Scotia, Ontario, Prince Edward Island, Quebec, and Saskatchewan. Several of the provinces were former
British colonies, and Quebec was originally a French colony, while others were added as Canada grew. The three territories are Northwest Territories, Nunavut,
and Yukon, which govern the rest of the area of the former British North America. Together, the provinces and territories make up the world's second - largest
country by area.
</item 21>

<item 22>
WXKC
WXKC (99.9 FM, "Classy 100") is a radio station in Erie, Pennsylvania. It plays adult contemporary music and is owned by Cumulus Media.
</item 22>

<item 23>
CJRM-FM
CJRM-FM is a Canadian radio station, broadcasting at 97.3 FM in Labrador City. It is a Francophone community radio station branded as Rafale FM. Although still
a licensed station, it has not broadcast regularly since 2015, due to a combination of technical and staffing problems.
</item 23>

<item 24>
CKRD-FM
Owned by Touch Canada Broadcasting (2006) Inc. (the general partner) and 1188011 Alberta Ltd. and Touch Canada Broadcasting Inc. (the limited partners),
carrying on business as Touch Canada Broadcasting Limited Partnership, the station received Canadian Radio-television and Telecommunications Commission on
December 8, 2009.
</item 24>

<item 25>
North American Free Trade Agreement
The earlier Canada -- United States Free Trade Agreement had been controversial and divisive in Canada, and the 1988 Canadian election involved discussion on
the issue. In that election, more Canadians voted for anti-free trade parties (the Liberals and the New Democrats) but the split caused more seats in parliament
to be won by the pro-free trade Progressive Conservatives (PCs). Mulroney and the PCs had a parliamentary majority and were easily able to pass the 1987 Canada
- U.S. FTA and NAFTA bills. However, he was replaced as Conservative leader and prime minister by Kim Campbell. Campbell led the PC party into the 1993 election
where they were decimated by the Liberal Party under Jean Chrétien, who had campaigned on a promise to renegotiate or abrogate NAFTA; however, Chrétien
subsequently negotiated two supplemental agreements with the new U.S. president. In the U.S., Bush, who had worked to ``fast track ''the signing prior to the
end of his term, ran out of time and had to pass the required ratification and signing of the implementation law to incoming president Bill Clinton.
</item 25>

<item 26>
American Chronicles
American Chronicles is a documentary television program that was broadcast by Fox Broadcasting Company as part of its 1990 fall lineup.
</item 26>

<item 27>
CKHJ
CKHJ is a Canadian radio station in Fredericton, New Brunswick broadcasting at 1260 on the AM dial. The station broadcasts a country music format under the
"Pure Country" branding. The station is owned by Bell Media which also owns sister stations CFXY-FM and CIBX-FM.
</item 27>

<item 28>
Clive Hale
Clive Hale (1937 – 5 June 2005) was an Australian television news and current affairs presenter on the Australian Broadcasting Corporation (ABC) for 38 years.
</item 28>

<item 29>
Roy MacSkimming
Born in Ottawa, Ontario and educated at the University of Toronto, MacSkimming broke into book publishing in 1964 at Clarke, Irwin and later co-founded New
Press, one of Canada's leading small presses of the 1970s. He has been books editor and literary columnist at "The Toronto Star", and has contributed to a
number of newspapers and periodicals, including "The Globe and Mail", "The Ottawa Citizen", "Maclean's" and "Saturday Night". MacSkimming has served as
publishing officer with the Canada Council for the Arts, and policy director of the Association of Canadian Publishers.
</item 29>

<item 30>
BBC Television
The domestic TV BBC television channels are broadcast without any commercial advertising and collectively they account for more than 30% of all UK viewing. The
services are funded by a television licence.
</item 30>

<item 31>
George VI
In May and June 1939, the King and Queen toured Canada and the United States. From Ottawa, the royal couple were accompanied throughout by Canadian Prime
Minister William Lyon Mackenzie King, to present themselves in North America as King and Queen of Canada. George was the first reigning monarch of Canada to
visit North America, although he had been to Canada previously as Prince Albert and as Duke of York. Both Governor General of Canada Lord Tweedsmuir and
Mackenzie King hoped that the King's presence in Canada would demonstrate the principles of the Statute of Westminster 1931, which gave full sovereignty to the
British Dominions. On 19 May, George VI personally accepted and approved the Letter of Credence of the new U.S. Ambassador to Canada, Daniel Calhoun Roper; gave
Royal Assent to nine parliamentary bills; and ratified two international treaties with the Great Seal of Canada. The official royal tour historian, Gustave
Lanctot, wrote "the Statute of Westminster had assumed full reality" and George gave a speech emphasising "the free and equal association of the nations of the
Commonwealth".
</item 31>

<item 32>
BC Lions
The BC Lions are a professional Canadian football team competing in the West Division of the Canadian Football League (CFL). Based in Vancouver, British
Columbia, the Lions play their home games at BC Place.
</item 32>

<item 33>
List of Canadian monarchs
Listed here are the monarchs who reigned over the French and British colonies of Canada, followed by the British Dominion of Canada, and finally the present -
day sovereign state of Canada. The date of the first claim by a monarch over Canada varies, with most sources giving the year as 1497, when John Cabot made
landfall somewhere on the North American coast (likely either modern - day Newfoundland or Nova Scotia), and claimed the land for England on behalf of King
Henry VII. However, some sources instead put this date at 1534 when the word ``Canada ''was first used to refer to the French colony of Canada, which was
founded in the name of King Francis I. Monarchical governance subsequently evolved under a continuous succession of French, British, and eventually uniquely
Canadian sovereigns. Since the first claim by Henry VII, there have been 33 sovereigns of Canada, including two sets of co-sovereigns.
</item 33>

<item 34>
RBC Bank
On June 19, 2011, PNC Financial Services agreed to buy RBC Bank USA from Royal Bank of Canada for $3.45 billion. The sale of RBC Bank closed in March 2012. Upon
acquisition, all RBC Bank branches were rebranded as PNC branches and the RBC Bank brand became dormant for US customers.
</item 34>

<item 35>
CKDH-FM
CKDH-FM is a Canadian radio station broadcasting at 101.7 FM in Amherst, Nova Scotia, owned by the Maritime Broadcasting System, and currently offers a country
music format.
</item 35>

<item 36>
CKCW-FM
CKCW-FM is a Canadian radio station broadcasting at 94.5 FM in Moncton, New Brunswick. The station plays a hot adult contemporary format branded as "K94.5" and
is owned by the Maritime Broadcasting System.
</item 36>

<item 37>
Ontario Provincial Confederation of Regions Party
The Ontario Provincial Confederation of Regions Party is a minor political party in Ontario, Canada, the provincial branch of the now-defunct Confederation of
Regions Party of Canada. The party was founded in 1989, around the time the federal CoR was dissolved, and remains the last Confederation of Regions Party in
Canada.
</item 37>

<item 38>
Confederation Bridge
The Confederation Bridge (French: Pont de la Confédération) spans the Abegweit Passage of Northumberland Strait. It links Prince Edward Island with mainland New
Brunswick, Canada. Before its official naming, Prince Edward Islanders often referred to the bridge as the ``Fixed Link ''. Construction took place from October
1993 to May 1997 and cost C $1.3 billion. The 12.9 - kilometre (8 mi) bridge opened on May 31, 1997.
</item 38>

<item 39>
CKNR-FM
CKNR-FM is a Canadian radio station, which broadcasts an adult contemporary format at 94.1 MHz in Elliot Lake, Ontario. The station uses the on-air brand "Moose
FM".
</item 39>

<item 40>
House of Commons of Canada
House of Commons of Canada Chambre des communes du Canada 42nd Parliament Type Type Lower House of the Parliament of Canada Leadership Speaker Geoff Regan,
Liberal Since December 3, 2015 Prime Minister Justin Trudeau, Liberal Since November 4, 2015 Leader of the Official Opposition Andrew Scheer, Conservative Since
May 27, 2017 Leader of the Government in the House of Commons Bardish Chagger, Liberal Since August 19, 2016 Opposition House Leader Candice Bergen,
Conservative Since September 15, 2016 Structure Seats 338 Political groups HM Government Liberal Party (183) HM Loyal Opposition Conservative Party (97) Other
Parties New Democratic Party (44) Bloc Québécois (10) Green Party (1) Independent (2) Vacant (1) Salary C $172,700 (sessional indemnity effective April 1, 2017)
Elections Voting system First - past - the - post Last election October 19, 2015 Next election Scheduled for October 21, 2019 Meeting place Centre Block --
Parliament Hill Ottawa Website www.ourcommons.ca
</item 40>

<item 41>
Sony Music
In 1986, CBS sold its music publishing arm, CBS Songs, to Stephen Swid, Martin Bandier, and Charles Koppelman for $125 million making it the foundation of their
SBK Entertainment.
</item 41>

<item 42>
Lyle Vanclief
Born in Ameliasburg, Ontario, he was first elected to the House of Commons of Canada as a Liberal Member of Parliament representing the rural Ontario riding of
Prince Edward—Hastings in 1988. He was considered a strong supporter of Prime Minister Jean Chrétien, and was removed from the Canadian Cabinet when Paul Martin
succeeded Chrétien as Liberal leader and prime minister in 2003.
</item 42>

<item 43>
RCBC Plaza
The RCBC Plaza was designed by international architectural firm Skidmore, Owings & Merrill, LLP, in cooperation with local architectural firm W.V. Coscolluela &
Associates. The structural design was provided by international engineering company Skilling Ward Magnusson Barkshire in cooperation with local engineering
company R.S. Caparros Associates & Company. Project management services was provided by Bovis Lend Lease, while construction management works were provided by
Pacific Orient Consultants & Management, Inc. The Main Contractor was ECW Joint Venture consisting of EEI Corporation (Philippines), Concrete Constructions
(Australia) and Walter Bau (Germany). The superstructure construction works were self performed by ECW JV. EEI Corporation is also a part of the Yuchengco Group
of Companies.
</item 43>

<item 44>
General Electric
GE is a multinational conglomerate headquartered in Fairfield, Connecticut. Its main offices are located at 30 Rockefeller Plaza at Rockefeller Center in New
York City, known now as the Comcast Building. It was formerly known as the GE Building for the prominent GE logo on the roof; NBC's headquarters and main
studios are also located in the building. Through its RCA subsidiary, it has been associated with the center since its construction in the 1930s. GE moved its
corporate headquarters from the GE Building on Lexington Avenue to Fairfield in 1974.
</item 44>

<item 45>
CBC Television
With the closure of E! and other changes in the media landscape, several former CBC affiliates have since joined City or Global, or closed altogether.
</item 45>

<item 46>
The Globe and Mail
The Globe and Mail is a Canadian newspaper printed in five cities in western and central Canada. With a weekly readership of 2,018,923 in 2015, it is Canada's
most widely read newspaper on weekdays and Saturdays, although it falls slightly behind the Toronto Star in overall weekly circulation because the Star
publishes a Sunday edition while the Globe does not. The Globe and Mail is regarded by some as Canada's ``newspaper of record ''. The newspaper is owned by The
Woodbridge Company, based in Toronto.
</item 46>

<item 47>
Dominion Enterprises
Dominion Enterprises is a Norfolk, Virginia-based media and information services company for the automotive, real estate, and travel industries. It has Internet
and printed media operations. Dominion Enterprises was established in September 2006 by Landmark Media Enterprises (formerly Landmark Communications), following
a division of assets of its predecessor company, Trader Publishing, between shared owners Landmark and Cox Enterprises. In September 2017, Dominion Enterprises
sold ForRent.com to CoStar Group for $350 million in cash and $35 million worth of stock. In May 2017, Dominion Domains, division of Dominion Enterprises,
launched new website servicing the domain name industry.
</item 47>

<item 48>
WWBN
WWBN (101.5 FM, "Banana 101.5"), is a radio station broadcasting rock music to Flint and The Thumb areas of Michigan. Syndicated shows on Banana include the
morning comedy program "The Free Beer and Hot Wings Show", and music programs "Loudwire Nights with Toni Gonzalez " and "Hard Drive with Lou Brutus". It is also
the home of the weekly coach's show of the Ontario Hockey League's Flint Firebirds. It is owned by Townsquare Media and is a member of the Michigan Association
of Broadcasters.
</item 48>

<item 49>
CKGL
CKGL is a Canadian radio station, which broadcasts at 570 AM in Kitchener, Ontario. The station currently broadcasts a News/Talk format branded on-air as 570
News. The station is owned by Rogers Media.
</item 49>

<item 50>
WCCO-TV
WCCO-TV, virtual channel 4 (UHF digital channel 32), is a CBS owned-and-operated television station, licensed to Minneapolis, Minnesota, United States and
serving the Twin Cities television market. The station is owned by the CBS Television Stations subsidiary of CBS Corporation. WCCO-TV's studios are located on
South 11th Street along Nicollet Mall in downtown Minneapolis, and its transmitter is located at the Telefarm complex in Shoreview, Minnesota.
</item 50>

<item 51>
The Ritz-Carlton Hotel Company
Blackstone Real Estate Acquisitions of New York bought The Ritz - Carlton Boston at auction for $75 million in February 1998. A month later, Marriott
International of Bethesda, Maryland, acquired the hotel from Blackstone for $100 million. Marriott, which franchises and manages Marriott's 325,000 rooms, then
bought The Ritz - Carlton Hotel Co. and rights to The Ritz - Carlton name worldwide from W.B. Johnson for $290 million in a two - part transaction completed in
1998.
</item 51>

<item 52>
Sky UK
The service started on 1 September 1993 based on the idea from the then chief executive officer, Sam Chisholm and Rupert Murdoch, of converting the company
business strategy to an entirely fee-based concept. The new package included four channels formerly available free-to-air, broadcasting on Astra's satellites,
as well as introducing new channels. The service continued until the closure of BSkyB's analogue service on 27 September 2001, due to the launch and expansion
of the Sky Digital platform. Some of the channels did broadcast either in the clear or soft encrypted (whereby a Videocrypt decoder was required to decode,
without a subscription card) prior to their addition to the Sky Multichannels package. Within two months of the launch, BSkyB gained 400,000 new subscribers,
with the majority taking at least one premium channel as well, which helped BSkyB reach 3.5 million households by mid-1994. Michael Grade criticized the
operations in front of the Select Committee on National Heritage, mainly for the lack of original programming on many of the new channels.
</item 52>

<item 53>
Poplar Beach Resort Water Aerodrome
Poplar Beach Resort Water Aerodrome, , was located adjacent to Poplar Beach, British Columbia, Canada. The airport was listed as abandoned in the 15 March 2007
Canada Flight Supplement.
</item 53>

<item 54>
CKSY-FM
CKSY-FM is a radio station located in Chatham-Kent, Ontario. Owned by Blackburn Radio, the station broadcasts an adult contemporary format on 94.3 FM. CKSY is
co-owned with adult-hits station CKUE-FM and country-formatted CFCO-AM-FM.
</item 54>

<item 55>
FA Cup
ITV lost the rights to the FA Cup beginning with the 2014 -- 15 FA Cup, terrestrial rights will return to BBC Sport, with the final being shown on BBC One while
BT Sport hold the pay TV rights. Under this deal, the BBC will show around the same number of games as ITV and still having the first pick for each round.
</item 55>

<item 56>
Public Health Agency of Canada
The Public Health Agency of Canada (French: Agence de la santé publique du Canada) is an agency of the Government of Canada that is responsible for public
health, emergency preparedness, and response and infectious and chronic disease control and prevention. It was formed by Order in Council in 2004 and
subsequently by legislation that came into force December 15, 2006 and it is member of the Federal Health Portfolio (along with Health Canada, the Canadian
Institute of Health Research, and other organizations).
</item 56>

<item 57>
CKMP-FM
CKMP-FM is a Canadian radio station serving Calgary, Alberta broadcasting at 90.3 FM. Owned by Stingray Group, it broadcasts a CHR format branded as "90.3 Amp
Radio". The station first signed on the air in 2007 as an alternative rock station branded as "Fuel 90.3" with its original call letters CFUL-FM, before
adopting its current format in 2009. CKMP's studios are located on Centre Street in Eau Claire, while its transmitter is located on Old Banff Coach Road.
</item 57>

<item 58>
Vancouver Courier
The Vancouver Courier is a Canadian semiweekly local newspaper published in Vancouver, British Columbia, by the Van-Net chain owned by Glacier Media Group.
Currently, it is Canada's largest distributed community newspaper, with a weekly distribution of 265,000. The circulation estimate includes The "Vancouver
Courier", The "Vancouver Courier Downtown", and the "Vancouver Courier Westside", and The "Vancouver Courier Eastside" on Wednesdays.
</item 58>

<item 59>
David A. Galloway
David A. Galloway (born 1943), a Canadian, was the CEO of Torstar and was chairman of the board of Bank of Montreal from 2004 to 2012, which is also known as
BMO Financial Group.
</item 59>

<item 60>
Scarborough Town Centre
The Scarborough Town Centre (STC) is a shopping mall in Toronto, Ontario, Canada. Central to the Scarborough City Centre in the former city of Scarborough, it
is adjacent to the Scarborough Centre station and Scarborough Centre Bus Terminal. It was constructed by Oxford Properties and opened in 1973 to become the
sixth largest shopping mall in Canada, fourth largest in Ontario and third in Toronto by retail space.
</item 60>

<item 61>
2017 Conservative Party of Canada leadership election
The 2017 Conservative Party of Canada leadership election was held on May 27, 2017. Party members chose Andrew Scheer as leader, replacing Stephen Harper, who
led the Conservative Party of Canada as its leader from 2004 following the merger of the Canadian Alliance and Progressive Conservative parties. Harper led the
party through five federal elections: the party increased its seat count in the House of Commons in 2004, formed two minority governments in 2006, and 2008, and
then a majority government in 2011. Following the defeat of the party in the 2015 federal election on October 19, Harper tendered his resignation as party
leader. In a statement, Conservative Party President Harry Walsh said he had spoken to Harper, ``and he has instructed me to reach out to the newly elected
parliamentary caucus to appoint an Interim Leader and to implement the leadership selection process. ''
</item 61>

<item 62>
Cash Cab (American game show)
Cash Cab Title card for both Canadian and U.S. versions Genre Game show Created by Adam Wood Presented by Ben Bailey (New York version) Beth Melewski (Chicago
version) Country of origin United States Original language (s) English No. of seasons 6 Production Producer (s) Lion Television Running time 24 -- 26 minutes
Release Original network Discovery Channel Original release December 5, 2005 (2005 - 12 - 05) -- April 18, 2012 (2012 - 04 - 18) Chronology Related shows Cash
Cab External links Official website dsc.discovery.com/fansites/cashcab/cashcab.html
</item 62>

<item 63>
Confederation of Regions Party of Canada
The Confederation of Regions Party (CoR) was a right-wing federal political party in Canada founded in 1984 by Elmer Knutson. It was founded as a successor to
the Western Canada Federation (West-Fed), a non-partisan organization, to fight the Liberal Party of Canada. The CoR aimed to fill the void on the right of the
political spectrum left by the decline of the Social Credit Party of Canada and the growing unpopularity among westerners of the Progressive Conservative Party
of Canada under the leadership of Brian Mulroney.
</item 63>

<item 64>
Sony Music
ARC was acquired in 1938 by the Columbia Broadcasting System (CBS, which, in turn, had been formed by the Columbia Phonograph Company, but then sold off). ARC
was renamed Columbia Recording Corporation. The Columbia Phonograph Company had international subsidiaries and affiliates such as the Columbia Graphophone
Company in the United Kingdom, but they were sold off prior to CBS acquiring American Columbia. RCA Victor Records executive Ted Wallerstein convinced CBS head
William S. Paley to buy ARC and Paley made Wallerstein head of the newly acquired record company. The renamed company made Columbia its flagship label with Okeh
its subsidiary label while deemphasizing ARC's other labels. This allowed ARC's leased labels Brunswick Records and Vocalion Records to revert to former owner
Warner Bros. which sold the labels to Decca Records. Columbia kept the Brunswick catalogue recorded from December 1931 onward which was reissued on the Columbia
label as well as the Vocalion label material from the same time period which was reissued on the Okeh label.
</item 64>

<item 65>
NHL on ABC
The NHL on ABC is the branding formerly used for broadcasts of National Hockey League (NHL) games televised on the American Broadcasting Company (ABC) in the
United States. The network first broadcast NHL games during the 1992–93 season under a time-buy agreement with ESPN; ABC resumed regular season game telecasts
on February 6, 2000, as part of a joint contract with ESPN that also gave ABC the rights to select games from each round of the Stanley Cup playoffs.
</item 65>

<item 66>
MCA Records
MCA Records was an American record label owned by MCA Inc., which later gave way to the larger MCA Music Entertainment Group (now Universal Music Group), which
the label was part of until its dissolution in 2003. The label's country division MCA Nashville is a still active imprint of Universal Music Group Nashville.
</item 66>

<item 67>
Canadian Charter of Rights and Freedoms
The Canadian Charter of Rights and Freedoms (French: La Charte canadienne des droits et libertés), in Canada often simply the Charter, is a bill of rights
entrenched in the Constitution of Canada. It forms the first part of the Constitution Act, 1982. The Charter guarantees certain political rights to Canadian
citizens and civil rights of everyone in Canada from the policies and actions of all areas and levels of the government. It is designed to unify Canadians
around a set of principles that embody those rights. The Charter was signed into law by Queen Elizabeth II of Canada on April 17, 1982, along with the rest of
the Act.
</item 67>

<item 68>
Toronto Coach Terminal
The Toronto Coach Terminal is the central bus station for inter-city services in Toronto, Ontario, Canada. It is located at 610 Bay Street, in the city's
Downtown. The terminal is owned by Toronto Coach Terminal Inc., a wholly owned subsidiary of the Toronto Transit Commission (TTC). The TTC managed the station
directly until July 8, 2012, when it was leased out in its entirety to bus lines Coach Canada and Greyhound Canada for $1.2 million annually. Opened in 1931 as
the Gray Coach Terminal, the Art Deco style terminal was home base for Gray Coach, an interurban bus service then owned by the TTC. It replaced an earlier open
air terminal, Gray Line Terminal.
</item 68>

<item 69>
CBC Television
On August 18, 2011, the CRTC issued a decision that allows CBC's mandatory market rebroadcasting transmitters in analogue to remain on-air until August 31,
2012. Before that deadline, CBC's licence renewal process would take place and CBC's digital transition plans would be examined as part of that process. The
requirement remains for all of CBC's full-power transmitters occupying channels 52 to 69 to either relocate to channels 2 to 51 or become low-power
transmitters. In some cases, CBC has opted to reduce the power of existing transmitters to low-power transmitters, which will result in signal loss for some
viewers.
</item 69>

<item 70>
Fox Sports West and Prime Ticket
Fox Sports West and Prime Ticket are American regional sports networks owned by The Walt Disney Company, and operate as Fox Sports Networks affiliates. The
channels broadcast regional coverage of professional and collegiate sports events in California, focusing primarily on professional sports teams based in the
Greater Los Angeles area. Fox Sports West and Prime Ticket maintain general offices and studios based at the Staples Center in Downtown Los Angeles.
</item 70>

<item 71>
Olympic Channel (American TV channel)
Olympic Channel Launched July 15, 2017 (2017 - 07 - 15) (as the Olympic Channel) Owned by NBC Olympics United States Olympic Committee NBC Sports Group
(NBCUniversal) Picture format 1080i HDTV Slogan Home of Team USA Country United States Language English Broadcast area Nationwide Headquarters New York City,
New York Colorado Springs, Colorado Formerly called Bravo HD+ (2003 -- 2004) Universal HD (2004 -- 2017) Sister channel (s) NBCSN Golf Channel NBC Sports
Regional Networks Website Official website Availability Satellite DirecTV Channel 624 Dish Network Channel 389 Cable Xfinity Channel 1419 Altice USA Channel 225
Available on some cable systems Channel slots vary on each provider IPTV AT&T U-verse Channel 667 (SD) Channel 1667 (HD) Verizon FIOS Channel 91 (SD) Channel
591 (HD) Streaming media Hulu PlayStation Vue Sling TV DirecTV Now YouTube TV Fubo TV Internet Protocol television
</item 71>

<item 72>
Celebrity Big Brother (American TV series)
The main television coverage of Celebrity Big Brother was screened on CBS during the winter of the 2017 -- 18 network television season. CBS decided to schedule
the spin - off during the February 2018 sweeps period to counterprogram NBC's coverage of the 2018 Winter Olympics. Episodes aired on Sundays, Mondays,
Wednesdays, and Fridays with two special episodes on Thursday, February 8 and Saturday, February 24. All episodes aired for one hour and aired from 8: 00 - 9:
00 p.m. EST; the Friday episodes and the season finale, however, ran for two hours each (from 8: 00 - 10: 00 p.m. EST). The live Internet feeds returned for the
American version of Celebrity Big Brother as part of CBS All Access. Alongside the weekly shows on CBS, the companion series Big Brother: After Dark returned on
Pop under the title Celebrity Big Brother: After Dark. The show provided live coverage nightly from inside the House.
</item 72>

<item 73>
Hollywood Video
Hollywood Video ceased operations in May 2010, when Movie Gallery, its parent company, declared Chapter 7 bankruptcy. Its last US store closed its doors on July
31, 2010, whereas the last official one in Canada closed on August 8 of that year.
</item 73>

<item 74>
KXVO
KXVO signed on the air on June 10, 1995 as an affiliate of The WB, which debuted nationally almost five months earlier on January 11 of that year; the station
was originally owned by Cocola Broadcasting, but was operated by Pappas Telecasting under a local marketing agreement. In the interim six months, Omaha did have
access to the WB via cable and satellite providers through Chicago-based national superstation WGN. Cocola would later sell the station to Mitts Telecasting
Company in 2000, which retained the LMA with Pappas.
</item 74>

<item 75>
Corus Quay
Corus Quay, originally named First Waterfront Place, is an eight-storey commercial office tower located on a waterfront site in Toronto, Ontario, Canada. The
building is the first major development planned for the East Bayfront district, and completed construction at the foot of Jarvis Street. Corus Quay is Corus
Entertainment's new Toronto headquarters, consolidating its 10 locations and 1,200 employees into one site. The building was being developed by the Toronto
Economic Development Corporation (TEDCO), a city agency. Funding for the project came from TEDCO's equity, city loans and a million contribution from the city
contributed via Waterfront Toronto.
</item 75>

<item 76>
CBC Television
Some stations that broadcast from smaller cities are private affiliates of the CBC, that is, stations which are owned by commercial broadcasters but
predominantly incorporate CBC programming within their schedules. Such stations generally follow the CBC schedule, airing a minimum 40 hours per week of network
programming. However, they may opt out of some CBC programming in order to air locally produced programs, syndicated series or programs purchased from other
broadcasters, such as CTV Two, which do not have a broadcast outlet in the same market. In these cases, the CBC programming being displaced may be broadcast at
a different time than the network, or may not be broadcast on the station at all. Most private affiliates generally opt out of CBC's afternoon schedule and
Thursday night arts programming. Private affiliates carry the 10 p.m. broadcast of The National as a core part of the CBC schedule, but generally omitted the 11
p.m. repeat (which is no longer broadcast). Most private affiliates produce their own local newscasts for a duration of at least 35 minutes. Some of the private
affiliates have begun adding CBC's overnight programming to their schedules since the network began broadcasting 24 hours a day.
</item 76>

<item 77>
FATCA agreement between Canada and the United States
The FATCA agreement is an international agreement signed between Canada and the United States that allows the implementation of the Foreign Account Tax
Compliance Act (an Act of the U.S. Congress) in Canada. It is one of 30 intergovernmental agreements the US has concluded with other countries to implement the
FATCA.
</item 77>

<item 78>
CNBC Tonight
CNBC Tonight is a weeknight business news programme broadcast live from 1800 - 2000 HK/SG/TWN time on CNBC Asia from 16 February 2005 to 16 December 2005. It
took the timeslot vacated by 3 former CNBC Asia programmes, "Business Center", "The Asian Wall Street Journal" and "e". The two-hour programme combined the mix
of Asian and global news headlines, corporate news and personal finance. It also featured upscale lifestyle features on travel, health, food and leisure. CNBC
Tonight was co-hosted by May Lee and Teymoor Nabili.
</item 78>

<item 79>
Black Creek (Toronto)
Black Creek is a river in the Golden Horseshoe region of Ontario, Canada. It flows from the city of Vaughan in Regional Municipality of York to the Humber River
in Toronto. Black Creek is smaller than most of the waterways in the Greater Toronto Area.
</item 79>

<item 80>
RBC Bank
RBC Bank is the trading name of RBC Bank (Georgia), N.A., the United States-based retail banking division of the Royal Bank of Canada (RBC) which is targeted
toward Canadian snowbirds, expatriates, and frequent tourists.
</item 80>

<item 81>
CJXY-FM
CJXY-FM is a Canadian radio station, broadcasting at 107.9 FM and serving the Hamilton, Ontario market, licensed to the nearby city of Burlington. The station
broadcasts an active rock format as "Y108". CJXY's studios are located on Main Street West (next to Highway 403) in Hamilton, while its transmitter is located
atop the Niagara Escarpment near Burlington.
</item 81>

<item 82>
CJXX-FM
CJXX-FM is a Canadian radio station, broadcasting at 93.1 FM in Grande Prairie, Alberta. Owned by the Jim Pattison Broadcast Group, the station is branded as
Big Country 93.1 and broadcasts a country music format.
</item 82>

<item 83>
Canadian Football League
The Canadian Football League (CFL; French: Ligue canadienne de football, LCF) is a professional sports league in Canada. The CFL is the highest level of
competition in Canadian football. Its nine teams, which are located in nine separate cities, are divided into two divisions: the East Division, with four teams,
and the West Division with five teams.
</item 83>

<item 84>
Minority governments in Canada
In Canada's parliamentary system of responsible government, minority governments occur when no party has a majority of seats in the legislature. Typically, but
not necessarily, the party with a plurality of seats forms the government. In a minority situation, governments must rely on the support of other parties to
stay in power, providing less stability than a majority government. In Canada, political parties rarely form official coalition governments to form a majority.
</item 84>

<item 85>
KVCK (AM)
KVCK (1450 AM) is a radio station broadcasting a classic hits format to the Wolf Point, Montana, United States, area. The station is owned by WolfTrax
Broadcasting, LLC, and features programming from ABC Radio.
</item 85>

<item 86>
Complexe Maisonneuve
Complexe Maisonneuve is an office building complex in Montreal, Quebec, Canada. Complexe Maisonneuve is located on De la Gauchetière Street West between
University Street and Beaver Hall Hill. It is situated facing Victoria Square in the Quartier international district of Downtown Montreal, and is linked to
Montreal's Underground City and Square-Victoria-OACI Station on the Montreal Metro. The complex consists of two buildings, the Tour de la Banque Nationale and
700 de La Gauchetière. It was constructed in 1983, and the two towers share an underground base six floors deep.
</item 86>

<item 87>
Chris Bury
Christopher Robert "Chris" Bury (born December 10, 1953) is an American journalist at Al Jazeera America, where he is a correspondent for America Tonight. He is
best known for being a correspondent at ABC News "Nightline", where he also served as substitute anchor. Bury was also a national correspondent based in Chicago
for "World News with Diane Sawyer" and "Good Morning America".
</item 87>

<item 88>
North British and Mercantile Insurance
The North British and Mercantile Insurance Company was a British-based company founded in 1809 in Edinburgh and absorbed as a subsidiary of the Commercial Union
in 1959. The company was also known as the North British Insurance Company, North British Fire Office and North British Fire Insurance Company.
</item 88>

<item 89>
CFVR-FM
CFVR-FM is a Canadian radio station serving Fort McMurray, Alberta, Canada, broadcasting at 103.7 FM with a hot adult contemporary format branded on-air as Mix
103.7.
</item 89>

<item 90>
Plymouth
Plymouth is the regional television centre of BBC South West. A team of journalists are headquartered at Plymouth for the ITV West Country regional station,
after a merger with ITV West forced ITV Westcountry to close on 16 February 2009. The main local newspapers serving Plymouth are The Herald and Western Morning
News with Radio Plymouth , BBC Radio Devon, Heart South West , and Pirate FM being the main local radio stations.
</item 90>

<item 91>
CHRW-FM
CHRW-FM is a Canadian radio station, broadcasting at 94.9 FM in London, Ontario. It is licensed as a community-based campus radio station by the Canadian
Radio-television and Telecommunications Commission. The station broadcasts from Room 250 of the University Community Centre of the University of Western
Ontario.
</item 91>

<item 92>
CKVI-FM
CKVI-FM is a Canadian community radio station, owned and operated by Kingston Collegiate and Vocational Institute in Kingston, Ontario. The station broadcasts
at 91.9 on the FM dial, and uses the on-air brand "The Cave". CKVI was the first high school radio station to be granted a broadcasting license by the CRTC.
</item 92>

<item 93>
List of Bombardier CRJ operators
Produced by Bombardier Aerospace, aerospace division of the Canadian aerospace and defence company Bombardier Inc. the former CRJ100 and CRJ200 series are no
longer in production but still in active airline service, while the more recent CRJ700, CRJ900 and CRJ1000 series are in production and in service.
</item 93>

<item 94>
MSNBC
MSNBC is an American news cable and satellite television network that provides news coverage and political commentary from NBC News on current events. MSNBC is
owned by the NBCUniversal News Group, a unit of the NBCUniversal Television Group division of NBCUniversal (all of which are ultimately owned by Comcast). MSNBC
and its website were founded in 1996 under a partnership between Microsoft and General Electric's NBC unit, hence the network's naming. Although they had the
same name, msnbc.com and MSNBC maintained separate corporate structures and news operations. msnbc.com was headquartered on the Microsoft campus in Redmond,
Washington while MSNBC operated out of NBC's headquarters in New York City. Microsoft divested its stakes in the MSNBC channel in 2005 and in msnbc.com in July
2012. The general news site was rebranded as NBCNews.com, and a new msnbc.com was created as the online home of the cable channel.
</item 94>

<item 95>
Canadian Armed Forces
This unified institution consists of sea, land, and air elements referred to as the Royal Canadian Navy (RCN), Canadian Army, and Royal Canadian Air Force
(RCAF). Personnel may belong to either the Regular Force or the Reserve Force, which has four sub-components: the Primary Reserve, Supplementary Reserve, Cadet
Organizations Administration and Training Service, and the Canadian Rangers. Under the National Defence Act, the Canadian Armed Forces are an entity separate
and distinct from the Department of National Defence (the federal government department responsible for administration and formation of defence policy), which
also exists as the civilian support system for the Forces.
</item 95>

<item 96>
KNCH
KNCH (90.1 FM) is the National Public Radio station for the Concho Valley of west-central Texas. Licensed to San Angelo, it is owned by Texas Tech University
and operated out of Texas Tech's campus in Lubbock. However, it is branded as a separate station.
</item 96>

<item 97>
Canadian Political Science Association
The Canadian Political Science Association (Association canadienne de science politique) is an organization of political scientists in Canada. It is a bilingual
organization and publishes the bilingual journal "Canadian Journal of Political Science (Revue canadienne de science politique)". The organization is
headquartered in Ottawa, Ontario and has an annual convention in conjunction with the Canadian Federation for the Humanities and Social Sciences.
</item 97>

<item 98>
BBC Television
On 1 September 1939, two days before Britain declared war on Germany, the station was taken off air with little warning; the government was concerned that the
VHF transmissions would act as a beacon to enemy aircraft homing in on London. Also, many of the television service's technical staff and engineers would be
needed for the war effort, in particular on the radar programme. The last programme transmitted was a Mickey Mouse cartoon, Mickey's Gala Premier (1933), which
was followed by test transmissions; this account refuted the popular memory according to which broadcasting was suspended before the end of the cartoon.
</item 98>

<item 99>
Short Change
Short Change is a consumer affairs programme for children, broadcast on BBC One and later also the CBBC Channel. It is essentially a version of the prime-time
show "Watchdog" except that it is aimed at children. The show was first aired on 20 February 1994. It had 13 series; the last episode was broadcast on 9 July
2005.
</item 99>

<item 100>
Joe Flexer
In 1963 Flexer moved to Canada settling in Winnipeg, Manitoba where he became involved in the anti-war movement protesting the Vietnam War and participated in
the celebrated removal of Dow Chemical from the U of M campus. In 1968 he moved to Montreal. Following a brief stay in Israel in 1970, where he lived and worked
on kibbutz Gan-Shmuel, he moved back to Canada and settled in Toronto in 1970. There he joined the Waffle, a radical socialist tendency within the New
Democratic Party, becoming its provincial organizer in Ontario. Moving leftward, he helped form the Red Circle, a Marxist tendency within the Waffle. When the
Waffle was forced out of the NDP in 1972, Flexer and the Red Circle split with the Waffle, opposing its decision to leave the NDP, and tried to continue Marxist
activities within the NDP.
</item 100>
=== END ITEM id=5a63bc09c948d50a ===

=== ITEM id=f8291cf1acc53ee7 ===
Gold sentences and facts:
Sentence 0: Los Alamos (Spanish for "The Cottonwoods") is a census-designated place (CDP) in Santa Barbara County, California, United States. Although located in the Los Alamos Valley, the town of Los Alamos is usually considered to be a part of the Santa Ynez Valley community. Los Alamos is also connected to other cities Vandenberg AFB, Lompoc, Buellton, Solvang, and other Santa Barbara County cities. It is northwest of Los Angeles and south of San Francisco. The population was 1,890 at the 2010 census, up from 1,372 at the 2000 census.
  Fact 0.0: Los Alamos (Spanish for 'The Cottonwoods') is a census-designated place (CDP) in Santa Barbara County, California, United States.
  Fact 0.1: Although located in the Los Alamos Valley, the town of Los Alamos is usually considered to be a part of the Santa Ynez Valley community.
  Fact 0.2: Los Alamos is connected to other cities Vandenberg AFB, Lompoc, Buellton, Solvang, and other Santa Barbara County cities.
  Fact 0.3: Los Alamos is northwest of Los Angeles.
  Fact 0.4: Los Alamos is south of San Francisco.
  Fact 0.5: The population of Los Alamos was 1,890 at the 2010 census.
  Fact 0.6: The population of Los Alamos was up from 1,372 at the 2000 census.
Sentence 1: KQBA (107.5 FM, "Outlaw Country") is an American radio station licensed to Los Alamos, New Mexico, and serving the Santa Fe area and northern New Mexico. It is owned by Hutton Broadcasting and has a country music format.
  Fact 1.0: KQBA (107.5 FM, 'Outlaw Country') is an American radio station.
  Fact 1.1: KQBA is licensed to Los Alamos, New Mexico.
  Fact 1.2: KQBA serves the Santa Fe area and northern New Mexico.
  Fact 1.3: KQBA is owned by Hutton Broadcasting.
  Fact 1.4: KQBA has a country music format.

Retrieved items:
<item 1>
WKIB
WKIB (96.5 FM, "Mix 96.5") is a Top 40 music formatted radio station licensed to Anna, Illinois, and serving the Cape Girardeau, Missouri, area. The station's
transmitter is located in a rural area north of Cape Girardeau.
</item 1>

<item 2>
Los Alamos, California
Los Alamos (Spanish for "The Cottonwoods") is a census-designated place (CDP) in Santa Barbara County, California, United States. Although located in the Los
Alamos Valley, the town of Los Alamos is usually considered to be a part of the Santa Ynez Valley community. Los Alamos is also connected to other cities
Vandenberg AFB, Lompoc, Buellton, Solvang, and other Santa Barbara County cities. It is northwest of Los Angeles and south of San Francisco. The population was
1,890 at the 2010 census, up from 1,372 at the 2000 census.
</item 2>

<item 3>
KQBA
KQBA (107.5 FM, "Outlaw Country") is an American radio station licensed to Los Alamos, New Mexico, and serving the Santa Fe area and northern New Mexico. It is
owned by Hutton Broadcasting and has a country music format.
</item 3>

<item 4>
KKSS
KKSS (97.3 FM) is a commercial radio station located in Santa Fe, New Mexico, broadcasting to the Santa Fe and Albuquerque, New Mexico, area. KKSS airs an
urban-leaning rhythmic Top 40 music format branded as "Kiss 97.3". Owned by American General Media, its studios are located in Northeast Albuquerque (a mile
north of Central Avenue) and the transmitter tower is located west of Los Alamos.
</item 4>

<item 5>
DXAQ-AM
DXAQ (1404 kHz Davao City) Kingdom Radio was a flagship AM station of ACQ-Kingdom Broadcasting Network in the Philippines. The station's studio is located along
Philippine-Japan Friendship Highway, Catitipan in Davao City.
</item 5>

<item 6>
KVCK (AM)
KVCK (1450 AM) is a radio station broadcasting a classic hits format to the Wolf Point, Montana, United States, area. The station is owned by WolfTrax
Broadcasting, LLC, and features programming from ABC Radio.
</item 6>

<item 7>
KABG
KABG (98.5 MHz) is an American radio station licensed to Los Alamos, New Mexico serving the Santa Fe and Albuquerque radio markets. It is owned by American
General Media and has a classic hits format playing top 40 hits mostly from the 1970s to the early 1990s. Its studios are located in Northeast Albuquerque and
the transmitter tower is located west of Los Alamos, New Mexico.
</item 7>

<item 8>
KQSC
KQSC (1530 AM) is a radio station licensed to broadcast from Colorado Springs, Colorado, United States, with a daytime power of 15,000 watts, and can be heard
by day from the outskirts of Denver to the state's border with New Mexico.
</item 8>

<item 9>
KRQQ
KRQQ is an FM radio station in Tucson, Arizona, which is licensed to broadcast on the frequency of 93.7 MHz. It has a power of 93,000 watts effective radiated
power and is owned by . Its transmitter is on Tucson Mountain. Known as 93.7 KRQ, the station plays Top 40 (CHR) music, and its primary audience or demographic
is teens and young adults. Its studios are located north of downtown Tucson along Oracle Road.
</item 9>

<item 10>
KMJQ
KMJQ, (Majic 102.1), is an Urban Adult Contemporary-formatted radio station located in Houston, Texas. Owned by Radio One, it is one of the most well-programmed
heritage urban contemporary stations in the U.S. and has a strong listenership repertoire among listeners in Houston. Co-owned with KBXX and KROI, its studios
are located in the Greenway Plaza district, and its 100 kW transmitter is based outside Missouri City, Texas. It is one of the high-ranking stations in Greater
Houston, commanding a Top 5 position according to Arbitron, with KMJQ sometimes reaching number-one on many reports.
</item 10>
=== END ITEM id=f8291cf1acc53ee7 ===
