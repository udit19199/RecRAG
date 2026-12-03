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

=== ITEM id=8b980a30411b5ef6 ===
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
CIBX-FM
CIBX-FM is a radio station in Fredericton, New Brunswick, Canada, broadcasting at 106.9 FM. The station is owned by Bell Media and plays a Top 40 radio format
branded on-air as "Capital FM". (Fredericton is the capital city of the Province of New Brunswick.)
</item 1>

<item 2>
Sony Music
ARC was acquired in 1938 by the Columbia Broadcasting System (CBS, which, in turn, had been formed by the Columbia Phonograph Company, but then sold off). ARC
was renamed Columbia Recording Corporation. The Columbia Phonograph Company had international subsidiaries and affiliates such as the Columbia Graphophone
Company in the United Kingdom, but they were sold off prior to CBS acquiring American Columbia. RCA Victor Records executive Ted Wallerstein convinced CBS head
William S. Paley to buy ARC and Paley made Wallerstein head of the newly acquired record company. The renamed company made Columbia its flagship label with Okeh
its subsidiary label while deemphasizing ARC's other labels. This allowed ARC's leased labels Brunswick Records and Vocalion Records to revert to former owner
Warner Bros. which sold the labels to Decca Records. Columbia kept the Brunswick catalogue recorded from December 1931 onward which was reissued on the Columbia
label as well as the Vocalion label material from the same time period which was reissued on the Okeh label.
</item 2>

<item 3>
CKMP-FM
CKMP-FM is a Canadian radio station serving Calgary, Alberta broadcasting at 90.3 FM. Owned by Stingray Group, it broadcasts a CHR format branded as "90.3 Amp
Radio". The station first signed on the air in 2007 as an alternative rock station branded as "Fuel 90.3" with its original call letters CFUL-FM, before
adopting its current format in 2009. CKMP's studios are located on Centre Street in Eau Claire, while its transmitter is located on Old Banff Coach Road.
</item 3>

<item 4>
CBC Television
On August 18, 2011, the CRTC issued a decision that allows CBC's mandatory market rebroadcasting transmitters in analogue to remain on-air until August 31,
2012. Before that deadline, CBC's licence renewal process would take place and CBC's digital transition plans would be examined as part of that process. The
requirement remains for all of CBC's full-power transmitters occupying channels 52 to 69 to either relocate to channels 2 to 51 or become low-power
transmitters. In some cases, CBC has opted to reduce the power of existing transmitters to low-power transmitters, which will result in signal loss for some
viewers.
</item 4>

<item 5>
CBC Television
Some stations that broadcast from smaller cities are private affiliates of the CBC, that is, stations which are owned by commercial broadcasters but
predominantly incorporate CBC programming within their schedules. Such stations generally follow the CBC schedule, airing a minimum 40 hours per week of network
programming. However, they may opt out of some CBC programming in order to air locally produced programs, syndicated series or programs purchased from other
broadcasters, such as CTV Two, which do not have a broadcast outlet in the same market. In these cases, the CBC programming being displaced may be broadcast at
a different time than the network, or may not be broadcast on the station at all. Most private affiliates generally opt out of CBC's afternoon schedule and
Thursday night arts programming. Private affiliates carry the 10 p.m. broadcast of The National as a core part of the CBC schedule, but generally omitted the 11
p.m. repeat (which is no longer broadcast). Most private affiliates produce their own local newscasts for a duration of at least 35 minutes. Some of the private
affiliates have begun adding CBC's overnight programming to their schedules since the network began broadcasting 24 hours a day.
</item 5>

<item 6>
CKHJ
CKHJ is a Canadian radio station in Fredericton, New Brunswick broadcasting at 1260 on the AM dial. The station broadcasts a country music format under the
"Pure Country" branding. The station is owned by Bell Media which also owns sister stations CFXY-FM and CIBX-FM.
</item 6>

<item 7>
2017 Conservative Party of Canada leadership election
The 2017 Conservative Party of Canada leadership election was held on May 27, 2017. Party members chose Andrew Scheer as leader, replacing Stephen Harper, who
led the Conservative Party of Canada as its leader from 2004 following the merger of the Canadian Alliance and Progressive Conservative parties. Harper led the
party through five federal elections: the party increased its seat count in the House of Commons in 2004, formed two minority governments in 2006, and 2008, and
then a majority government in 2011. Following the defeat of the party in the 2015 federal election on October 19, Harper tendered his resignation as party
leader. In a statement, Conservative Party President Harry Walsh said he had spoken to Harper, ``and he has instructed me to reach out to the newly elected
parliamentary caucus to appoint an Interim Leader and to implement the leadership selection process. ''
</item 7>

<item 8>
KNCH
KNCH (90.1 FM) is the National Public Radio station for the Concho Valley of west-central Texas. Licensed to San Angelo, it is owned by Texas Tech University
and operated out of Texas Tech's campus in Lubbock. However, it is branded as a separate station.
</item 8>

<item 9>
Sky UK
The service started on 1 September 1993 based on the idea from the then chief executive officer, Sam Chisholm and Rupert Murdoch, of converting the company
business strategy to an entirely fee-based concept. The new package included four channels formerly available free-to-air, broadcasting on Astra's satellites,
as well as introducing new channels. The service continued until the closure of BSkyB's analogue service on 27 September 2001, due to the launch and expansion
of the Sky Digital platform. Some of the channels did broadcast either in the clear or soft encrypted (whereby a Videocrypt decoder was required to decode,
without a subscription card) prior to their addition to the Sky Multichannels package. Within two months of the launch, BSkyB gained 400,000 new subscribers,
with the majority taking at least one premium channel as well, which helped BSkyB reach 3.5 million households by mid-1994. Michael Grade criticized the
operations in front of the Select Committee on National Heritage, mainly for the lack of original programming on many of the new channels.
</item 9>

<item 10>
CKGL
CKGL is a Canadian radio station, which broadcasts at 570 AM in Kitchener, Ontario. The station currently broadcasts a News/Talk format branded on-air as 570
News. The station is owned by Rogers Media.
</item 10>

<item 11>
Lyle Vanclief
Born in Ameliasburg, Ontario, he was first elected to the House of Commons of Canada as a Liberal Member of Parliament representing the rural Ontario riding of
Prince Edward—Hastings in 1988. He was considered a strong supporter of Prime Minister Jean Chrétien, and was removed from the Canadian Cabinet when Paul Martin
succeeded Chrétien as Liberal leader and prime minister in 2003.
</item 11>

<item 12>
Vancouver Courier
The Vancouver Courier is a Canadian semiweekly local newspaper published in Vancouver, British Columbia, by the Van-Net chain owned by Glacier Media Group.
Currently, it is Canada's largest distributed community newspaper, with a weekly distribution of 265,000. The circulation estimate includes The "Vancouver
Courier", The "Vancouver Courier Downtown", and the "Vancouver Courier Westside", and The "Vancouver Courier Eastside" on Wednesdays.
</item 12>

<item 13>
NHL on ABC
The NHL on ABC is the branding formerly used for broadcasts of National Hockey League (NHL) games televised on the American Broadcasting Company (ABC) in the
United States. The network first broadcast NHL games during the 1992–93 season under a time-buy agreement with ESPN; ABC resumed regular season game telecasts
on February 6, 2000, as part of a joint contract with ESPN that also gave ABC the rights to select games from each round of the Stanley Cup playoffs.
</item 13>

<item 14>
Canadian Armed Forces
The RCAF and Joint Task Force (North) (JTFN) also maintain at various points throughout Canada's northern region a chain of forward operating locations, each
capable of supporting fighter operations. Elements of CF-18 squadrons periodically deploy to these airports for short training exercises or Arctic sovereignty
patrols.
</item 14>

<item 15>
WCCO-TV
WCCO-TV, virtual channel 4 (UHF digital channel 32), is a CBS owned-and-operated television station, licensed to Minneapolis, Minnesota, United States and
serving the Twin Cities television market. The station is owned by the CBS Television Stations subsidiary of CBS Corporation. WCCO-TV's studios are located on
South 11th Street along Nicollet Mall in downtown Minneapolis, and its transmitter is located at the Telefarm complex in Shoreview, Minnesota.
</item 15>

<item 16>
CKMX
CKMX is a Canadian radio station, broadcasting at 1060 AM in Calgary, Alberta owned by Bell Media. The station broadcasts a comedy format branded on-air as
Funny 1060AM. CKMX's studios are located on Centre Street in Eau Claire, while its transmitters are located near Southeast Calgary. At night it can be heard as
far west as Battle Ground, Washington and Snohomish, Washington.
</item 16>

<item 17>
CJRL-FM
CJRL-FM is a Canadian radio station, broadcasting at 89.5 FM in Kenora, Ontario. The station broadcasts an adult contemporary format branded as 89.5 The Lake.
</item 17>

<item 18>
Toronto Coach Terminal
The Toronto Coach Terminal is the central bus station for inter-city services in Toronto, Ontario, Canada. It is located at 610 Bay Street, in the city's
Downtown. The terminal is owned by Toronto Coach Terminal Inc., a wholly owned subsidiary of the Toronto Transit Commission (TTC). The TTC managed the station
directly until July 8, 2012, when it was leased out in its entirety to bus lines Coach Canada and Greyhound Canada for $1.2 million annually. Opened in 1931 as
the Gray Coach Terminal, the Art Deco style terminal was home base for Gray Coach, an interurban bus service then owned by the TTC. It replaced an earlier open
air terminal, Gray Line Terminal.
</item 18>

<item 19>
RBC Bank
On June 19, 2011, PNC Financial Services agreed to buy RBC Bank USA from Royal Bank of Canada for $3.45 billion. The sale of RBC Bank closed in March 2012. Upon
acquisition, all RBC Bank branches were rebranded as PNC branches and the RBC Bank brand became dormant for US customers.
</item 19>

<item 20>
CBC Television
Private CBC affiliates are not as common as they were in the past, as many such stations have been purchased either by the CBC itself or by Canwest Global or
CHUM Limited, respectively becoming E! or A-Channel (later A, now CTV Two) stations. One private CBC affiliate, CHBC-TV in Kelowna, joined E! (then known as CH)
on February 27, 2006. When a private CBC affiliate reaffiliates with another network, the CBC has normally added a retransmitter of its nearest O&O station to
ensure that CBC service is continued. However, due to an agreement between CHBC and CFJC-TV in Kamloops, CFJC also disaffiliated from the CBC on February 27,
2006, but no retransmitters were installed in the licence area. Former private CBC affiliates CKPG-TV Prince George and CHAT-TV Medicine Hat disaffiliated on
August 31, 2008 and joined E!, but the CBC announced it will not add new retransmitters to these areas. Incidentally, CFJC, CKPG and CHAT are all owned by an
independent media company, Jim Pattison Group.
</item 20>

<item 21>
Dominion Enterprises
Dominion Enterprises is a Norfolk, Virginia-based media and information services company for the automotive, real estate, and travel industries. It has Internet
and printed media operations. Dominion Enterprises was established in September 2006 by Landmark Media Enterprises (formerly Landmark Communications), following
a division of assets of its predecessor company, Trader Publishing, between shared owners Landmark and Cox Enterprises. In September 2017, Dominion Enterprises
sold ForRent.com to CoStar Group for $350 million in cash and $35 million worth of stock. In May 2017, Dominion Domains, division of Dominion Enterprises,
launched new website servicing the domain name industry.
</item 21>

<item 22>
CJCW
CJCW is a Canadian radio station broadcasting at 590 AM in Sussex, New Brunswick. The station plays an adult contemporary format and is owned & operated by the
Maritime Broadcasting System. The station has been on the air since June 1975.
</item 22>

<item 23>
CKVI-FM
CKVI-FM is a Canadian community radio station, owned and operated by Kingston Collegiate and Vocational Institute in Kingston, Ontario. The station broadcasts
at 91.9 on the FM dial, and uses the on-air brand "The Cave". CKVI was the first high school radio station to be granted a broadcasting license by the CRTC.
</item 23>

<item 24>
KXVO
KXVO signed on the air on June 10, 1995 as an affiliate of The WB, which debuted nationally almost five months earlier on January 11 of that year; the station
was originally owned by Cocola Broadcasting, but was operated by Pappas Telecasting under a local marketing agreement. In the interim six months, Omaha did have
access to the WB via cable and satellite providers through Chicago-based national superstation WGN. Cocola would later sell the station to Mitts Telecasting
Company in 2000, which retained the LMA with Pappas.
</item 24>

<item 25>
House of Commons of Canada
House of Commons of Canada Chambre des communes du Canada 42nd Parliament Type Type Lower House of the Parliament of Canada Leadership Speaker Geoff Regan,
Liberal Since December 3, 2015 Prime Minister Justin Trudeau, Liberal Since November 4, 2015 Leader of the Official Opposition Andrew Scheer, Conservative Since
May 27, 2017 Leader of the Government in the House of Commons Bardish Chagger, Liberal Since August 19, 2016 Opposition House Leader Candice Bergen,
Conservative Since September 15, 2016 Structure Seats 338 Political groups HM Government Liberal Party (183) HM Loyal Opposition Conservative Party (97) Other
Parties New Democratic Party (44) Bloc Québécois (10) Green Party (1) Independent (2) Vacant (1) Salary C $172,700 (sessional indemnity effective April 1, 2017)
Elections Voting system First - past - the - post Last election October 19, 2015 Next election Scheduled for October 21, 2019 Meeting place Centre Block --
Parliament Hill Ottawa Website www.ourcommons.ca
</item 25>

<item 26>
CJBC-FM
CJBC-FM is a public Canadian radio station, broadcasting at 90.3 MHz in Toronto, Ontario. A French-language station, it airs the programming of Radio-Canada's
Ici Musique network. CJBC's studios are located in the Canadian Broadcasting Centre, while its transmitter is located atop First Canadian Place in Toronto's
Financial District.
</item 26>

<item 27>
Scarborough Town Centre
The Scarborough Town Centre (STC) is a shopping mall in Toronto, Ontario, Canada. Central to the Scarborough City Centre in the former city of Scarborough, it
is adjacent to the Scarborough Centre station and Scarborough Centre Bus Terminal. It was constructed by Oxford Properties and opened in 1973 to become the
sixth largest shopping mall in Canada, fourth largest in Ontario and third in Toronto by retail space.
</item 27>

<item 28>
The Globe and Mail
The Globe and Mail is a Canadian newspaper printed in five cities in western and central Canada. With a weekly readership of 2,018,923 in 2015, it is Canada's
most widely read newspaper on weekdays and Saturdays, although it falls slightly behind the Toronto Star in overall weekly circulation because the Star
publishes a Sunday edition while the Globe does not. The Globe and Mail is regarded by some as Canada's ``newspaper of record ''. The newspaper is owned by The
Woodbridge Company, based in Toronto.
</item 28>

<item 29>
CJRM-FM
CJRM-FM is a Canadian radio station, broadcasting at 97.3 FM in Labrador City. It is a Francophone community radio station branded as Rafale FM. Although still
a licensed station, it has not broadcast regularly since 2015, due to a combination of technical and staffing problems.
</item 29>

<item 30>
CKNR-FM
CKNR-FM is a Canadian radio station, which broadcasts an adult contemporary format at 94.1 MHz in Elliot Lake, Ontario. The station uses the on-air brand "Moose
FM".
</item 30>

<item 31>
CKDH-FM
CKDH-FM is a Canadian radio station broadcasting at 101.7 FM in Amherst, Nova Scotia, owned by the Maritime Broadcasting System, and currently offers a country
music format.
</item 31>

<item 32>
CKCW-FM
CKCW-FM is a Canadian radio station broadcasting at 94.5 FM in Moncton, New Brunswick. The station plays a hot adult contemporary format branded as "K94.5" and
is owned by the Maritime Broadcasting System.
</item 32>

<item 33>
CBC Television
With the closure of E! and other changes in the media landscape, several former CBC affiliates have since joined City or Global, or closed altogether.
</item 33>

<item 34>
CFVS-DT
CFVS-DT (branded on-air as V Abitibi-Témiscamingue) is a French language television station affiliated with V, serving Quebec's Abitibi-Témiscamingue region
that is licensed to Val-d'Or, Quebec, Canada. It broadcasts a digital signal on UHF channel 15 (or virtual channel 25.1 via PSIP) from a transmitter near Route
Québec Lithium in La Corne, and operates a rebroadcaster in Rouyn-Noranda (CFVS-DT-1) on UHF channel 20. Both transmitters flash-cut to digital on September 1,
2011.
</item 34>

<item 35>
CILB-FM
CILB-FM is a Canadian radio station broadcasting a classic hits format at 103.5 FM in Lac La Biche, Alberta. The station is branded as boom 103.5 and was owned
by Newcap Broadcasting until they were bought out by Stingray Digital.
</item 35>

<item 36>
CBVE-FM
Although it is a semi-satellite of CBME-FM in Montreal, most of the station's operations are in Quebec City except for master control, which is based at the
Canadian Broadcasting Centre in Toronto.
</item 36>

<item 37>
CKSY-FM
CKSY-FM is a radio station located in Chatham-Kent, Ontario. Owned by Blackburn Radio, the station broadcasts an adult contemporary format on 94.3 FM. CKSY is
co-owned with adult-hits station CKUE-FM and country-formatted CFCO-AM-FM.
</item 37>

<item 38>
CJXX-FM
CJXX-FM is a Canadian radio station, broadcasting at 93.1 FM in Grande Prairie, Alberta. Owned by the Jim Pattison Broadcast Group, the station is branded as
Big Country 93.1 and broadcasts a country music format.
</item 38>

<item 39>
Sony Music
In 1986, CBS sold its music publishing arm, CBS Songs, to Stephen Swid, Martin Bandier, and Charles Koppelman for $125 million making it the foundation of their
SBK Entertainment.
</item 39>

<item 40>
United Church of Canada
The United Church of Canada (French: Église unie du Canada) is a mainline Reformed denomination and the largest Protestant Christian denomination in Canada, and
the largest Canadian Christian denomination after the Catholic Church. In 2011, Statistics Canada reported approximately 2 million people identifying as
adherents. The United Church was founded in 1925 as a merger of four Protestant denominations with a total combined membership of about 600,000 members: the
Methodist Church, Canada, the Congregational Union of Ontario and Quebec, two - thirds of the congregations of the Presbyterian Church in Canada, and the
Association of Local Union Churches, a movement predominantly of the Canadian Prairie provinces. The Canadian Conference of the Evangelical United Brethren
Church joined the United Church of Canada on January 1, 1968.
</item 40>

<item 41>
Olympic Channel (American TV channel)
Olympic Channel Launched July 15, 2017 (2017 - 07 - 15) (as the Olympic Channel) Owned by NBC Olympics United States Olympic Committee NBC Sports Group
(NBCUniversal) Picture format 1080i HDTV Slogan Home of Team USA Country United States Language English Broadcast area Nationwide Headquarters New York City,
New York Colorado Springs, Colorado Formerly called Bravo HD+ (2003 -- 2004) Universal HD (2004 -- 2017) Sister channel (s) NBCSN Golf Channel NBC Sports
Regional Networks Website Official website Availability Satellite DirecTV Channel 624 Dish Network Channel 389 Cable Xfinity Channel 1419 Altice USA Channel 225
Available on some cable systems Channel slots vary on each provider IPTV AT&T U-verse Channel 667 (SD) Channel 1667 (HD) Verizon FIOS Channel 91 (SD) Channel
591 (HD) Streaming media Hulu PlayStation Vue Sling TV DirecTV Now YouTube TV Fubo TV Internet Protocol television
</item 41>

<item 42>
David A. Galloway
David A. Galloway (born 1943), a Canadian, was the CEO of Torstar and was chairman of the board of Bank of Montreal from 2004 to 2012, which is also known as
BMO Financial Group.
</item 42>

<item 43>
CKRD-FM
Owned by Touch Canada Broadcasting (2006) Inc. (the general partner) and 1188011 Alberta Ltd. and Touch Canada Broadcasting Inc. (the limited partners),
carrying on business as Touch Canada Broadcasting Limited Partnership, the station received Canadian Radio-television and Telecommunications Commission on
December 8, 2009.
</item 43>

<item 44>
CHRW-FM
CHRW-FM is a Canadian radio station, broadcasting at 94.9 FM in London, Ontario. It is licensed as a community-based campus radio station by the Canadian
Radio-television and Telecommunications Commission. The station broadcasts from Room 250 of the University Community Centre of the University of Western
Ontario.
</item 44>

<item 45>
CJXY-FM
CJXY-FM is a Canadian radio station, broadcasting at 107.9 FM and serving the Hamilton, Ontario market, licensed to the nearby city of Burlington. The station
broadcasts an active rock format as "Y108". CJXY's studios are located on Main Street West (next to Highway 403) in Hamilton, while its transmitter is located
atop the Niagara Escarpment near Burlington.
</item 45>

<item 46>
MSNBC
MSNBC is an American news cable and satellite television network that provides news coverage and political commentary from NBC News on current events. MSNBC is
owned by the NBCUniversal News Group, a unit of the NBCUniversal Television Group division of NBCUniversal (all of which are ultimately owned by Comcast). MSNBC
and its website were founded in 1996 under a partnership between Microsoft and General Electric's NBC unit, hence the network's naming. Although they had the
same name, msnbc.com and MSNBC maintained separate corporate structures and news operations. msnbc.com was headquartered on the Microsoft campus in Redmond,
Washington while MSNBC operated out of NBC's headquarters in New York City. Microsoft divested its stakes in the MSNBC channel in 2005 and in msnbc.com in July
2012. The general news site was rebranded as NBCNews.com, and a new msnbc.com was created as the online home of the cable channel.
</item 46>

<item 47>
Corus Quay
Corus Quay, originally named First Waterfront Place, is an eight-storey commercial office tower located on a waterfront site in Toronto, Ontario, Canada. The
building is the first major development planned for the East Bayfront district, and completed construction at the foot of Jarvis Street. Corus Quay is Corus
Entertainment's new Toronto headquarters, consolidating its 10 locations and 1,200 employees into one site. The building was being developed by the Toronto
Economic Development Corporation (TEDCO), a city agency. Funding for the project came from TEDCO's equity, city loans and a million contribution from the city
contributed via Waterfront Toronto.
</item 47>

<item 48>
Joe Flexer
In 1963 Flexer moved to Canada settling in Winnipeg, Manitoba where he became involved in the anti-war movement protesting the Vietnam War and participated in
the celebrated removal of Dow Chemical from the U of M campus. In 1968 he moved to Montreal. Following a brief stay in Israel in 1970, where he lived and worked
on kibbutz Gan-Shmuel, he moved back to Canada and settled in Toronto in 1970. There he joined the Waffle, a radical socialist tendency within the New
Democratic Party, becoming its provincial organizer in Ontario. Moving leftward, he helped form the Red Circle, a Marxist tendency within the Waffle. When the
Waffle was forced out of the NDP in 1972, Flexer and the Red Circle split with the Waffle, opposing its decision to leave the NDP, and tried to continue Marxist
activities within the NDP.
</item 48>

<item 49>
CNBC Tonight
CNBC Tonight is a weeknight business news programme broadcast live from 1800 - 2000 HK/SG/TWN time on CNBC Asia from 16 February 2005 to 16 December 2005. It
took the timeslot vacated by 3 former CNBC Asia programmes, "Business Center", "The Asian Wall Street Journal" and "e". The two-hour programme combined the mix
of Asian and global news headlines, corporate news and personal finance. It also featured upscale lifestyle features on travel, health, food and leisure. CNBC
Tonight was co-hosted by May Lee and Teymoor Nabili.
</item 49>

<item 50>
North American Free Trade Agreement
The earlier Canada -- United States Free Trade Agreement had been controversial and divisive in Canada, and the 1988 Canadian election involved discussion on
the issue. In that election, more Canadians voted for anti-free trade parties (the Liberals and the New Democrats) but the split caused more seats in parliament
to be won by the pro-free trade Progressive Conservatives (PCs). Mulroney and the PCs had a parliamentary majority and were easily able to pass the 1987 Canada
- U.S. FTA and NAFTA bills. However, he was replaced as Conservative leader and prime minister by Kim Campbell. Campbell led the PC party into the 1993 election
where they were decimated by the Liberal Party under Jean Chrétien, who had campaigned on a promise to renegotiate or abrogate NAFTA; however, Chrétien
subsequently negotiated two supplemental agreements with the new U.S. president. In the U.S., Bush, who had worked to ``fast track ''the signing prior to the
end of his term, ran out of time and had to pass the required ratification and signing of the implementation law to incoming president Bill Clinton.
</item 50>
=== END ITEM id=8b980a30411b5ef6 ===

=== ITEM id=0d413769a6b02565 ===
Gold sentences and facts:
Sentence 0: Tre straniere a Roma, also known as "Three Strangers in Rome", is a 1958 Italian romantic comedy film directed by Claudio Gora starring Claudia Cardinale. The film was one of the very first movies with Claudia Cardinale in a leading role.
  Fact 0.0: Tre straniere a Roma, also known as 'Three Strangers in Rome', is a 1958 Italian romantic comedy film.
  Fact 0.1: Tre straniere a Roma was directed by Claudio Gora.
  Fact 0.2: Tre straniere a Roma stars Claudia Cardinale.
  Fact 0.3: Tre straniere a Roma was one of the very first movies with Claudia Cardinale in a leading role.
Sentence 1: Claudia Cardinale was born Claude Joséphine Rose Cardinale in La Goulette, a neighborhood of Tunis, French protectorate of Tunisia, on 15 April 1938. Her mother, Yolande Greco, was born in Tunisia to Sicilian emigrants from Trapani. Her maternal grandparents had a small shipbuilding firm in Trapani, but later settled in La Goulette, where a large Italian community existed. Her father, Francesco Cardinale, was a railway worker, born in Gela, Sicily. Her native languages were French, Tunisian Arabic, and the Sicilian language of her parents. She did not learn to speak Italian until she had already begun to be cast for Italian films.
  Fact 1.0: Claudia Cardinale was born Claude Joséphine Rose Cardinale.
  Fact 1.1: Claudia Cardinale was born in La Goulette, a neighborhood of Tunis, French protectorate of Tunisia.
  Fact 1.2: Claudia Cardinale was born on 15 April 1938.
  Fact 1.3: Claudia Cardinale's mother, Yolande Greco, was born in Tunisia.
  Fact 1.4: Yolande Greco was born to Sicilian emigrants from Trapani.
  Fact 1.5: Claudia Cardinale's maternal grandparents had a small shipbuilding firm in Trapani.
  Fact 1.6: Claudia Cardinale's maternal grandparents later settled in La Goulette, where a large Italian community existed.
  Fact 1.7: Claudia Cardinale's father, Francesco Cardinale, was a railway worker.
  Fact 1.8: Francesco Cardinale was born in Gela, Sicily.
  Fact 1.9: Claudia Cardinale's native languages were French, Tunisian Arabic, and the Sicilian language of her parents.
  Fact 1.10: Claudia Cardinale did not learn to speak Italian until she had already begun to be cast for Italian films.

Retrieved items:
<item 1>
Three Coins in the Fountain (film)
Upon its theatrical release, the film received generally positive reviews, particularly for its color and CinemaScope wide - screen cinematography of Italian
filming locations. In his review in The New York Times, Bosley Crowther wrote, ``Three Coins in the Fountain is quite clearly a film in which the locale comes
first. However, the nonsense of its fable tumbles nicely within the picture frame. ''Crowther underscored the film's visual appeal to the audiences of his time.
</item 1>

<item 2>
Juliet of the Spirits
Juliet of the Spirits () is a 1965 Italian-French fantasy comedy-drama film directed by Federico Fellini and starring Giulietta Masina, Sandra Milo, Mario Pisu,
Valentina Cortese, and Valeska Gert. The film is about the visions, memories, and mysticism of a middle-aged woman that help her find the strength to leave her
philandering husband. The film uses "caricatural types and dream situations to represent a psychic landscape." It was Fellini's first feature-length color film,
but followed his use of color in "The Temptation of Doctor Antonio" episode in the portmanteau film "Boccaccio '70" (1962). "Juliet of the Spirits" won a Golden
Globe Award for Best Foreign Language Film in 1966.
</item 2>

<item 3>
Will Our Heroes Be Able to Find Their Friend Who Has Mysteriously Disappeared in Africa?
Riusciranno i nostri eroi a ritrovare l'amico misteriosamente scomparso in Africa?, internationally released as Will Our Heroes Be Able to Find Their Friend Who
Has Mysteriously Disappeared in Africa?, is a 1968 Italian comedy film directed by Ettore Scola. Production of the film started in 1965, with the working title
"Mister Sabatini, suppongo" ("Mister Sabatini, I suppose"). It inaugurated in Italy a brief vogue of kilometric titles.
</item 3>

<item 4>
Trevi Fountain
The Trevi Fountain () is a fountain in the Trevi district in Rome, Italy, designed by Italian architect Nicola Salvi and completed by Giuseppe Pannini and
several others. Standing high and wide, it is the largest Baroque fountain in the city and the most famous fountain in the world. The fountain has appeared in
several notable films, including "Roman Holiday", Federico Fellini's "La Dolce Vita", the eponymous "Three Coins in the Fountain", "The Lizzie McGuire Movie",
and "Sabrina Goes to Rome".
</item 4>

<item 5>
Strange Planet
Strange Planet is a 1999 Australian comedy directed by Emma-Kate Croghan and starring Claudia Karvan. It was Croghan's follow up to "Love and Other
Catastrophes" and used many of the same cast and crew.
</item 5>

<item 6>
Perfect Strangers (TV series)
The start of season 3 in fall 1987 found Larry and Balki in a new, larger apartment where Balki had his own room instead of sleeping on a fold - out sofa.
External shots clearly depict a new apartment building. According to season 6, episode 13, Larry and Balki's address is 711 Coldwell Street, Apt # 209, Chicago,
Illinois. The characters never made reference to the move, and Jennifer and Mary Anne were still co-tenants in the new surroundings.
</item 6>

<item 7>
Three Strangers in Rome
Tre straniere a Roma, also known as "Three Strangers in Rome", is a 1958 Italian romantic comedy film directed by Claudio Gora starring Claudia Cardinale. The
film was one of the very first movies with Claudia Cardinale in a leading role.
</item 7>

<item 8>
The Night in Lisbon
The Night in Lisbon () is a novel by Erich Maria Remarque published in 1962. It revolves around the plight of two German refugees in the opening months of World
War II. One of the refugees relates their story during the course of a single night in Lisbon in 1942. The story he recounts is mainly a romantic one, and also
contains a lot of action with arrests, escapes and near-misses. The novel is realistic, Remarque was himself a German refugee (although the novel is fictional
and only loosely based on the experience of Remarque's friend, novelist Hans Habe), and provides insight into refugee life in Europe during the early days of
the war. The book completed what was known as Remarque’s "emigre trilogy" along with "Flotsam" and "Arch of Triumph". It was Remarque's last completed work.
</item 8>

<item 9>
The Saint in New York (film)
The Saint in New York is an American 1938 crime film, directed by Ben Holmes and adapted from Leslie Charteris's novel of the same name by Charles Kaufman and
Mortimer Offner. After a police lieutenant is killed, the New York Police Department enlists gentleman criminal Simon Templar to fight criminal elements in the
city.
</item 9>

<item 10>
Seven Slaves Against the World
Seven Slaves Against the World (Italian: "Gli schiavi più forti del mondo"; also known as Seven Slaves Against Rome) is a 1964 Italian sword-and-sandal
adventure film, directed by Michele Lupo, produced by Elio Scardamaglia, written by Lupo and Roberto Gianviti and starring Roger Browne, Gordon Mitchell and
Arnaldo Fabrizio. First released in Italy in 1964, it premiered in New York City, United States on August 18, 1965.
</item 10>
=== END ITEM id=0d413769a6b02565 ===
