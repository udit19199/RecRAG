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

=== ITEM id=41e188c39d6d39c4 ===
Gold sentences and facts:
Sentence 0: The Daily News, originally the Palo Alto Daily News, is a free newspaper owned by MediaNews Group and located in Menlo Park. It was formerly published seven days a week and at one point had a circulation of 67,000 (a figure that included five zoned editions which no longer exist). The "Daily News" is distributed in red newspaper racks and in stores, coffee shops, restaurants, schools and major workplaces. As of April 7, 2009 the paper ceased to be published as "The Palo Alto Daily News" and was consolidated with other San Francisco Peninsula "Daily News" titles; it published five days a week, Tuesday through Saturday. Weekday editions were delivered to selected homes. While continuing to publish daily online, "The Daily News" cut its print edition back to three days a week in 2013, and one day a week in 2015.
  Fact 0.0: The Daily News, originally the Palo Alto Daily News, is a free newspaper owned by MediaNews Group and located in Menlo Park.
  Fact 0.1: The Daily News was formerly published seven days a week.
  Fact 0.2: The Daily News at one point had a circulation of 67,000.
  Fact 0.3: The 67,000 circulation figure included five zoned editions which no longer exist.
  Fact 0.4: The Daily News is distributed in red newspaper racks and in stores, coffee shops, restaurants, schools and major workplaces.
  Fact 0.5: As of April 7, 2009, the paper ceased to be published as 'The Palo Alto Daily News'.
  Fact 0.6: As of April 7, 2009, the paper was consolidated with other San Francisco Peninsula 'Daily News' titles.
  Fact 0.7: After April 7, 2009, the paper published five days a week, Tuesday through Saturday.
  Fact 0.8: Weekday editions of the paper were delivered to selected homes.
  Fact 0.9: The Daily News continued to publish daily online.
  Fact 0.10: The Daily News cut its print edition back to three days a week in 2013.
  Fact 0.11: The Daily News cut its print edition back to one day a week in 2015.
Sentence 1: In December, 2013, the Herald's parent company Media News Group merged to become Digital First Media. In the year to come, the paper underwent a "reorganization plan" which included a redesign of both the newspaper and website, the move of newspaper production out-of-area, as well as a change in editor.
  Fact 1.0: In December 2013, the Herald's parent company Media News Group merged to become Digital First Media.
  Fact 1.1: In the year after December 2013, the Herald underwent a 'reorganization plan'.
  Fact 1.2: The Herald's reorganization plan included a redesign of both the newspaper and website.
  Fact 1.3: The Herald's reorganization plan included the move of newspaper production out-of-area.
  Fact 1.4: The Herald's reorganization plan included a change in editor.

Retrieved items:
<item 1>
Le Mauricien
Le Mauricien is a French-language newspaper, based and distributed in Mauritius. The newspaper, founded in 1908, is released daily and is one of the most read
in Mauritius. The publishers, Le Mauricien Ltd., also publish "Week-End", "Week-End Scope" and "Turf Magazine". It is an independent newspaper.
</item 1>

<item 2>
Ralph de Toledano
Ralph de Toledano (1916–2007) was a 20th-century American writer in the conservative movement in the United States throughout the second half of the 20th
century. A friend of Richard Nixon, he was a journalist and editor of "Newsweek" and the "National Review", and the author of 26 books, including two novels and
a book of poetry. Besides his political contributions, he also wrote about music, particularly jazz.
</item 2>

<item 3>
New York Giants Radio Network
The New York Giants Radio Network is a broadcast radio network based in New York City, the official radio broadcaster of the New York Giants. The network's
radio broadcasts are currently flagshipped at WFAN, a station owned by CBS Radio. Overflow radio casts air on WCBS, WFAN's corporate sibling
</item 3>

<item 4>
Marketwired
Marketwired is a press release distribution service headquartered in Toronto, Ontario, Canada. Marketwired was founded in 1993 and incorporated in the U.S. in
1999. The company distributes press releases via traditional methods (Associated Press, Bloomberg, etc.) as well as new media methods and other services.
</item 4>

<item 5>
Fox & Friends
Fox & Friends is a daily morning conservative news / talk program that airs on Fox News Channel, hosted by Steve Doocy, Brian Kilmeade, and Ainsley Earhardt.
</item 5>

<item 6>
Northern Journal
The Northern Journal is a weekly newspaper based out of Fort Smith, Northwest Territories, Canada. As of 2013, the "Northern Journal" provides coverage of
events in the Northwest Territories, alongside "NWT News/North". It also covers the Municipality of Wood Buffalo in northeastern Alberta, including Fort
Chipewyan, Fort McMurray and the oilsands industry. Up until January 2011, the "Northern Journal" was operated as the "Slave River Journal", until owner Don
Jaque made the decision to extend the scope of his publication to include the entirety of the Northwest Territories. The "Northern Journal" had a stated
circulation of 4,000, as of June 2013. In addition to resident journalists, "Northern Journal" draws from a number of freelance writers and photographers across
the NWT including regular contributors in Yellowknife.
</item 6>

<item 7>
William Bross Lloyd
William Bross Lloyd (February 24, 1875 – June 30, 1946) was an American attorney and political activist. The oldest son of the muckraking journalist Henry
Demarest Lloyd and Jessie Bross, daughter of "Chicago Tribune" founder William Bross, William Bross Lloyd is best remembered as a founding member and financial
angel of the fledgling Communist Labor Party of America, forerunner of the Communist Party USA.
</item 7>

<item 8>
La Stampa
La Stampa (meaning "The Press" in English) is an Italian daily newspaper published in Turin, Italy. It is distributed in Italy and other European nations. It is
one of the oldest newspapers in Italy.
</item 8>

<item 9>
MicroProse
In 1993, the company lost most of their UK-based personnel and became a subsidiary of Spectrum HoloByte. Subsequent cuts and corporate policies led to Sid
Meier, Jeff Briggs and Brian Reynolds leaving and forming Firaxis Games in 1996, as MicroProse closed its ex-Simtex development studio in Austin, Texas. In
1998, following an unsuccessful buyout attempt by GT Interactive Software, the struggling MicroProse (Spectrum HoloByte) became a wholly owned subsidiary of
Hasbro Interactive and its development studios in Alameda, California and Chapel Hill, North Carolina were closed the following year. In 2001, MicroProse ceased
to exist as an entity and Hasbro Interactive sold the MicroProse intellectual properties to Infogrames Entertainment, SA. MicroProse UK's former main office in
Chipping Sodbury was closed in 2002, followed by the company's former headquarters in Hunt Valley, Maryland in 2003.
</item 9>

<item 10>
Len Turner
Len Turner is a former news anchor and reporter who appeared regularly on American local television stations from 1990-2008. From 2006-2008, he was an anchor
and a reporter for News 12 New Jersey, a 24-hour all news channel in the New York City metropolitan area. From 2005-2006, he was a reporter for WTXF, the Fox
Broadcasting station in Philadelphia. In 2005, he received an Emmy Award for coverage of spot news from the National Academy of Television Arts and Sciences. He
also has appeared on the following U.S. television stations: KTVI, St. Louis, WPTV-TV West Palm Beach, Florida, WEAR-TV Pensacola, Florida and WUFT-TV
Gainesville, Florida. His work has appeared on the following national networks: CNN, CNN Headline News, CNN.com, The Weather Channel, Fox News Channel, MSNBC.
His work has appeared on local broadcast stations via these feed services: CNN Newsource, NBC NewsChannel, ABC NewsOne, and Fox News Edge.
</item 10>

<item 11>
Le Parisien
Le Parisien (; French for "The Parisian") is a French daily newspaper covering both international and national news, and local news of Paris and its suburbs. It
is owned by LVMH Moët Hennessy Louis Vuitton SE, better known as LVMH.
</item 11>

<item 12>
Western Islands (publisher)
Western Islands is the publishing arm of the John Birch Society; it is located in Appleton, Wisconsin, USA, where the society has its headquarters.
</item 12>

<item 13>
Daily Reporter (Greenfield, Indiana)
The Daily Reporter is an American daily newspaper published Mondays through Saturdays in Greenfield, Indiana. It is owned by Home News Enterprises.
</item 13>

<item 14>
Inland Valley Daily Bulletin
Donrey Media formed the paper in 1990 by merging the "Progress Bulletin" of Pomona with "The Daily Report" of Ontario. Donrey had owned both papers since 1967.
It is now owned by Digital First Media, who took control of the paper from Donrey in 1999.
</item 14>

<item 15>
El Acil
El Acil (), meaning "The Authentic", is an Algerian daily newspaper in French language published in Constantine, capital of the north-east of Algeria. The
newspaper was established in 1993. It belongs to the EURL Inter-Med-Info group, which owns the Arabic "Al Acil" and "L'Authentic", another French-language
newspaper. "El Acil"′s manager is Nacer Tafraout, and the editor is Abdelkrim Zerzouri.
</item 15>

<item 16>
The New New Rules
The New New Rules: A Funny Look At How Everybody But Me Has Their Head Up Their Ass is a book by Bill Maher. It is the sequel to his 2005 book, "". The book was
published in late 2011 by Blue Rider Press, an imprint of Penguin Books.
</item 16>

<item 17>
Enos Bronson
Enos Bronson (March 31, 1774–April 22, 1823) was an American writer and newspaper publisher. A graduate of Yale College, he became the first head of the newly
founded Deerfield Academy.
</item 17>

<item 18>
Fisher Brothers
Fisher Brothers is a real estate firm in New York City. It was formed by Martin Fisher in 1915, soon joined by his brothers Larry (born 1907), and Zachary (born
1910). The Fisher family has substantial real estate holdings in New York City and elsewhere and are considered one of the "royal families" of New York real
estate, alongside such clans as the Dursts, Roses, Rudins, and Tishmans. The family's fortune was estimated at $800 million in 1988.
</item 18>

<item 19>
Charles Chauncey Burr
Charles Chauncey Burr (1817–1883) was an American journalist, author, and publisher. A native of Maine, he became an intimate friend of Edgar Allan Poe and his
family, and published a number of magazines and newspapers.
</item 19>

<item 20>
New York Times Co. v. United States
President Richard Nixon had claimed executive authority to force the Times to suspend publication of classified information in its possession. The question
before the court was whether the constitutional freedom of the press, guaranteed by the First Amendment, was subordinate to a claimed need of the executive
branch of government to maintain the secrecy of information. The Supreme Court ruled that the First Amendment did protect the right of The New York Times to
print the materials.
</item 20>

<item 21>
The Washington Post
The Washington Post is an American daily newspaper founded on December 6, 1877. It is the largest newspaper published in Washington, D.C., the capital city of
the United States, and has a particular emphasis on national politics. Its slogan is ``Democracy Dies in Darkness. ''Daily broadsheet editions are printed for
the District of Columbia, Maryland, and Virginia.
</item 21>

<item 22>
Alfred E. Neuman
Alfred E. Neuman is the fictitious mascot and cover boy of the American humor magazine Mad. The character's face had drifted through U.S. iconography for
decades before being claimed by Mad editor Harvey Kurtzman in 1954 and later named by the magazine's second editor Al Feldstein in 1956. Since his debut in Mad,
Neuman's likeness has appeared on the cover of all but a handful of the magazine's 550 + issues, distinguished by jug ears, a missing front tooth, and one eye
lower than the other. His face is rarely seen in profile; he has virtually always been shown in front view, directly from behind, or in silhouette.
</item 22>

<item 23>
Metropolis International
Metropolis International Group Limited, established in 1994, is a predominantly UK-based media and technology group specialising in business, consumer and
travel media including awards, events and websites, business software, and reward and benefit programmes. It currently has 300 employees and runs offices in
West London, Croydon, Bolton, Chester, Dublin, Acton and New York City. The company's headquarters are currently located in Acton, West London.
</item 23>

<item 24>
The Globe and Mail
The Globe and Mail is a Canadian newspaper printed in five cities in western and central Canada. With a weekly readership of 2,018,923 in 2015, it is Canada's
most widely read newspaper on weekdays and Saturdays, although it falls slightly behind the Toronto Star in overall weekly circulation because the Star
publishes a Sunday edition while the Globe does not. The Globe and Mail is regarded by some as Canada's ``newspaper of record ''. The newspaper is owned by The
Woodbridge Company, based in Toronto.
</item 24>

<item 25>
The New England Quarterly
The New England Quarterly is a peer-reviewed academic journal consisting of articles on New England's cultural, literary, political, and social history. The
journal contains essays, interpretations of traditional texts, essay reviews and book reviews. "The New England Quarterly" was established in 1928 and is
published by MIT Press for The New England Quarterly Inc., a nonprofit sponsored by the University of Massachusetts Boston and the Colonial Society of
Massachusetts, and supported by the Massachusetts Cultural Council. MIT Press began publishing the journal in 2007.
</item 25>

<item 26>
Harley-Davidson
In 1981, AMF sold the company to a group of 13 investors led by Vaughn Beals and Willie G. Davidson for $80 million. Inventory was strictly controlled using the
just - in - time system.
</item 26>

<item 27>
Bruce Chadwick
Bruce Chadwick spent 23 years as a journalist with the New York Daily News before earning a doctorate in American history in 1994 at Rutgers University, where
he now teaches part-time. Bruce Chadwick is also known as the world’s greatest professor.
</item 27>

<item 28>
Oklahoma City
There are numerous community and international newspapers locally that cater to the city's ethnic mosaic; such as The Black Chronicle, headquartered in the
Eastside, the OK VIETIMES and Oklahoma Chinese Times, located in Asia District, and various Hispanic community publications. The Campus is the student newspaper
at Oklahoma City University. Gay publications include The Gayly Oklahoman.
</item 28>

<item 29>
Tilman Fertitta
Tilman Joseph Fertitta (born June 25, 1957) is an American businessman and television personality. He is the chairman, CEO, and sole owner of Landry's, Inc.,
one of the largest restaurant corporations in the United States. In 2013, his net worth was estimated at $2.4 billion, placing him at No. 235 on the Forbes 400
list of the wealthiest Americans; Forbes calls him the ``World's Richest Restaurateur ''.
</item 29>

<item 30>
Helen Vlachos
Helen Vlachos was the daughter, and only child, of Georgios Vlachos, who founded "Kathimerini", one of Greece's premier newspapers, in 1919. She worked as a
journalist in her father's newspaper and covered the Berlin Olympics in 1936. During World War II, her father refused to cooperate with the Nazi occupation
government and closed down "Kathimerini". During the war she worked as a nurse.
</item 30>

<item 31>
Ann Arbor, Michigan
The Ann Arbor News, owned by the Michigan-based Booth Newspapers chain, is the major daily newspaper serving Ann Arbor and the rest of Washtenaw County. The
newspaper ended its 174-year print run in 2009, due to economic difficulties. It was replaced by AnnArbor.com, but returned to a limited print publication under
its former name in 2013. Another Ann Arbor-based publication that has ceased production was the Ann Arbor Paper, a free monthly. Ann Arbor has been said to be
the first significant city to lose its only daily paper. The Ann Arbor Chronicle, an online newspaper, covered local news, including meetings of the library
board, county commission, and DDA until September 3, 2014.
</item 31>

<item 32>
Sony Music
In 1986, CBS sold its music publishing arm, CBS Songs, to Stephen Swid, Martin Bandier, and Charles Koppelman for $125 million making it the foundation of their
SBK Entertainment.
</item 32>

<item 33>
The North Star (anti-slavery newspaper)
The North Star was a nineteenth - century anti-slavery newspaper published from the Talman Building in Rochester, New York by abolitionist Frederick Douglass.
The paper commenced publication on December 3, 1847 and ceased as The North Star in June 1851 when it merged with Gerrit Smith's Liberty Party Paper (based in
Syracuse, New York) to form Frederick Douglass' Paper. The North Star's slogan was ``Right is of no Sex -- Truth is of no Color -- God is the Father of us all,
and we are all Brethren. ''
</item 33>

<item 34>
MSNBC
MSNBC is an American news cable and satellite television network that provides news coverage and political commentary from NBC News on current events. MSNBC is
owned by the NBCUniversal News Group, a unit of the NBCUniversal Television Group division of NBCUniversal (all of which are ultimately owned by Comcast). MSNBC
and its website were founded in 1996 under a partnership between Microsoft and General Electric's NBC unit, hence the network's naming. Although they had the
same name, msnbc.com and MSNBC maintained separate corporate structures and news operations. msnbc.com was headquartered on the Microsoft campus in Redmond,
Washington while MSNBC operated out of NBC's headquarters in New York City. Microsoft divested its stakes in the MSNBC channel in 2005 and in msnbc.com in July
2012. The general news site was rebranded as NBCNews.com, and a new msnbc.com was created as the online home of the cable channel.
</item 34>

<item 35>
Disney Theatrical Productions
Disney Theatrical Productions Limited (DTP), also known as Disney on Broadway, is the flagship stageplay and musical production company of the Disney Theatrical
Group, a subsidiary of The Walt Disney Studios, a major business unit of The Walt Disney Company.
</item 35>

<item 36>
David Means
David Means (born October 17, 1961) is an American short story writer and novelist based in Nyack, New York. His stories have appeared in many publications,
including "Esquire", "The New Yorker", and "Harper's". They are frequently set in the Midwest or the Rust Belt, or along the Hudson River in New York.
</item 36>

<item 37>
NRC Handelsblad
NRC Handelsblad (), often abbreviated to NRC, is a daily evening newspaper published in the Netherlands by NRC Media. It is generally accepted as the country's
newspaper of record.
</item 37>

<item 38>
Politics Daily
Politics Daily was an American political journalism web site launched by AOL News in April 2009. It described itself as a "political news magazine for the
general reader."
</item 38>

<item 39>
New York City
The present mayor is Bill de Blasio, the first Democrat since 1993. He was elected in 2013 with over 73% of the vote, and assumed office on January 1, 2014.
</item 39>

<item 40>
Jules Witcover
Witcover was born in Union City, New Jersey. Witcover began working in Washington for Newhouse Newspapers in 1954. He was reportedly steps away from where
Robert F. Kennedy was shot in 1968. He was also one of the reporters featured in the 1972 book on campaign journalism, "The Boys on the Bus", and eventually
came to be seen as a "journalistic institution," according to media critic Howard Kurtz.
</item 40>

<item 41>
Florence Meyer
She was born in New York City, the eldest daughter of Eugene Meyer (1875–1959), future publisher of the Washington Post, and Agnes Elizabeth (Ernst) Meyer
(1887–1970). Her younger sister was the future Washington Post publisher Katharine Graham. Her father was Jewish and her mother was Lutheran, from a family of
German descent. Along with her four siblings, she was baptized as a Lutheran but attended an Episcopal church.
</item 41>

<item 42>
Rajyasamacharam
Rajyasamacharam Editor Dr. Herman Gundert First issue June 1847 Final issue December 1850 Company Basal Evangelical Mission society (BMS) Country India Based in
Illikkunnu
</item 42>

<item 43>
The Journal of Life Sciences
The Journal of Life Sciences is a full-color bimonthly American magazine and daily website published in San Francisco since May 2007. Owned by Burrill & Company
and the California Healthcare Institute , TJOLS reports on how developments in the life sciences affect society, business, and policy.
</item 43>

<item 44>
James A. Farley Building
The James A. Farley Building is the main United States Postal Service building in New York City. It is located in Midtown Manhattan and was built along with the
original Pennsylvania Station in 1912. The building is famous for bearing the United States Postal Service creed: "Neither snow nor rain nor heat nor gloom of
night stays these couriers from the swift completion of their appointed rounds."
</item 44>

<item 45>
The Times
The Times, along with the British Film Institute, sponsors the "The Times" bfi London Film Festival. It also sponsors the Cheltenham Literature Festival and the
Asia House Festival of Asian Literature at Asia House, London.
</item 45>

<item 46>
Royal Dutch Shell
In November 2004, following a period of turmoil caused by the revelation that Shell had been overstating its oil reserves, it was announced that the Shell Group
would move to a single capital structure, creating a new parent company to be named Royal Dutch Shell plc, with its primary listing on the London Stock
Exchange, a secondary listing on the Amsterdam Stock Exchange, its headquarters and tax residency in The Hague, Netherlands and its registered office in London.
The unification was completed on 20 July 2005 and the original owners delisted their companies from the respective exchanges. On 20 July 2005, the Shell
Transport & Trading Company plc was delisted from the LSE, where as, Royal Dutch Petroleum Company from NYSE on 18 November 2005. The shares of the company were
issued at a 60/40 advantage for the shareholders of Royal Dutch in line with the original ownership of the Shell Group.
</item 46>

<item 47>
CBC Television
With the closure of E! and other changes in the media landscape, several former CBC affiliates have since joined City or Global, or closed altogether.
</item 47>

<item 48>
ABC World News Tonight
ABC World News Tonight (titled as ABC World News Tonight with David Muir for its weeknight broadcasts since September 2014 and simply ABC World News Tonight for
its weekend broadcasts) is the flagship daily evening television news program of ABC News, the news division of the American Broadcasting Company (ABC)
television network in the United States. Since 2014, the program's weekday broadcasts have been anchored by David Muir. Cecilia Vega and Tom Llamas rotated as
anchors of the Saturday editions and Sunday editions until Llamas was named sole weekend anchor in January 2017.
</item 48>

<item 49>
David A. Galloway
David A. Galloway (born 1943), a Canadian, was the CEO of Torstar and was chairman of the board of Bank of Montreal from 2004 to 2012, which is also known as
BMO Financial Group.
</item 49>

<item 50>
Hicky's Bengal Gazette
Hicky's Bengal Gazette or the Original Calcutta General Advertiser was an English language weekly newspaper published in Kolkata (then Calcutta), the capital of
British India. It was the first newspaper printed in Asia, and was published for two years, before the East India Company seized the newspaper's types and
printing press. Founded by James Augustus Hicky, a highly eccentric Irishman who had previously spent two years in jail for debt, the newspaper was a strong
critic of the administration of the Governor General Warren Hastings. The newspaper was important for its provocative journalism well before its time and its
fight for free expression in India.
</item 50>

<item 51>
Bruce Davidson (photographer)
Bruce Landon Davidson (born September 5, 1933) is an American photographer. He has been a member of the Magnum Photos agency since 1958. His photographs,
notably those taken in Harlem, New York City, have been widely exhibited and published. He is known for photographing communities usually hostile to outsiders.
</item 51>

<item 52>
Boston
Various LGBT publications serve the city's large LGBT (lesbian, gay, bisexual and transgender) community such as The Rainbow Times, the only minority and
lesbian-owned LGBT newsmagazine. Founded in 2006, The Rainbow Times is now based out of Boston, but serves all of New England.
</item 52>

<item 53>
Bergensposten
Bergensposten is a defunct newspaper published in Bergen, Norway from 1 March 1854 until 1893 when it merged with "Bergens Tidende". The editor at the start was
Johannes Steen who later became prime minister of Norway.
</item 53>

<item 54>
Chasing News
Chasing News with Bill Spadea (formerly Chasing New Jersey and Chasing News) is a news and talk show program broadcast by WWOR-TV, a MyNetworkTV O&O based in
Secaucus, New Jersey and serving New York City, and sister to Fox flagship station WNYW-TV. The program airs nightly at 11 PM on WWOR and is rerun on WNYW and
its sister station, WTXF-TV.
</item 54>

<item 55>
The Times
On 26 July 2012, to coincide with the official start of the London 2012 Olympics and the issuing of a series of souvenir front covers, The Times added the
suffix "of London" to its masthead.
</item 55>

<item 56>
Marvel Comics
A series of new editors-in-chief oversaw the company during another slow time for the industry. Once again, Marvel attempted to diversify, and with the updating
of the Comics Code achieved moderate to strong success with titles themed to horror (The Tomb of Dracula), martial arts, (Shang-Chi: Master of Kung Fu),
sword-and-sorcery (Conan the Barbarian, Red Sonja), satire (Howard the Duck) and science fiction (2001: A Space Odyssey, "Killraven" in Amazing Adventures,
Battlestar Galactica, Star Trek, and, late in the decade, the long-running Star Wars series). Some of these were published in larger-format black and white
magazines, under its Curtis Magazines imprint. Marvel was able to capitalize on its successful superhero comics of the previous decade by acquiring a new
newsstand distributor and greatly expanding its comics line. Marvel pulled ahead of rival DC Comics in 1972, during a time when the price and format of the
standard newsstand comic were in flux.
</item 56>

<item 57>
Vancouver Courier
The Vancouver Courier is a Canadian semiweekly local newspaper published in Vancouver, British Columbia, by the Van-Net chain owned by Glacier Media Group.
Currently, it is Canada's largest distributed community newspaper, with a weekly distribution of 265,000. The circulation estimate includes The "Vancouver
Courier", The "Vancouver Courier Downtown", and the "Vancouver Courier Westside", and The "Vancouver Courier Eastside" on Wednesdays.
</item 57>

<item 58>
Cambodge Soir
Cambodge Soir was a weekly newspaper published in Cambodia and it was the most important French language Cambodian newspaper of the country. It was edited in
Phnom Penh and distributed in different Cambodian provinces, among French speaking foreigners and Cambodians. The newspaper closed down in 2010.
</item 58>

<item 59>
The Sun (United Kingdom)
Politically, The Sun in the early Murdoch years, remained nominally Labour. It supported the Labour Party led by Harold Wilson in the 1970 General Election,
with the headline "Why It Must Be Labour" but by February 1974 it was calling for a vote for the Conservative Party led by Edward Heath while suggesting that it
might support a Labour Party led by James Callaghan or Roy Jenkins. In the October election an editorial asserted: "ALL our instincts are left rather than right
and we would vote for any able politician who would describe himself as a Social Democrat."
</item 59>

<item 60>
Nydalens Compagnie
Nydalens Compagnie was a company in Nydalen, Oslo, Norway. It was founded in 1845 as a textile manufacturer, and from 1963 to 1998 it was a real estate company.
</item 60>

<item 61>
Curry Coastal Pilot
The "Curry Coastal Pilot is" a biweekly newspaper published in Brookings, Oregon, United States, since 1946. It is published on Wednesdays and Saturdays by
Western Communications and has a circulation of 5,223.
</item 61>

<item 62>
Linda Greenhouse
Linda Joyce Greenhouse (born January 9, 1947) is the Knight Distinguished Journalist in Residence and Joseph M. Goldstein Lecturer in Law at Yale Law School.
She is a Pulitzer Prize-winning reporter who covered the United States Supreme Court for nearly three decades for "The New York Times". She is President of the
American Philosophical Society (since 2017), and a member of the Phi Beta Kappa Senate.
</item 62>

<item 63>
The Monterey County Herald
In December, 2013, the Herald's parent company Media News Group merged to become Digital First Media. In the year to come, the paper underwent a "reorganization
plan" which included a redesign of both the newspaper and website, the move of newspaper production out-of-area, as well as a change in editor.
</item 63>

<item 64>
General Electric
GE is a multinational conglomerate headquartered in Fairfield, Connecticut. Its main offices are located at 30 Rockefeller Plaza at Rockefeller Center in New
York City, known now as the Comcast Building. It was formerly known as the GE Building for the prominent GE logo on the roof; NBC's headquarters and main
studios are also located in the building. Through its RCA subsidiary, it has been associated with the center since its construction in the 1930s. GE moved its
corporate headquarters from the GE Building on Lexington Avenue to Fairfield in 1974.
</item 64>

<item 65>
Marvel Comics
Goodman increased the price and size of Marvel's November 1971 cover-dated comics from 15 cents for 36 pages total to 25 cents for 52 pages. DC followed suit,
but Marvel the following month dropped its comics to 20 cents for 36 pages, offering a lower-priced product with a higher distributor discount.
</item 65>

<item 66>
Sunday Mercury (New York)
The Sunday Mercury (1839–1896) (sometimes referred to as the New York Sunday Mercury) was a weekly Sunday newspaper published in New York City that grew to
become the highest-circulation weekly newspaper (at least by its own claims) in the United States at its peak. It was known for publishing and popularizing the
work of many notable 19th-century writers, including Charles Farrar Browne and Robert Henry Newell, and was the first Eastern paper to publish Mark Twain. It
was also the first newspaper to provide regular coverage of baseball, and was popular for the extensive war correspondence from soldiers it published during the
Civil War.
</item 66>

<item 67>
Haarlems Dagblad
The Haarlems Dagblad is a regional newspaper in Haarlem, Netherlands. It makes claim to being the newspaper with the oldest publishing history in the world,
even if this claim is based on its (forced) merger with another title.
</item 67>

<item 68>
The Sun (United Kingdom)
Murdoch has responded to some of the arguments against the newspaper by saying that critics are "snobs" who want to "impose their tastes on everyone else",
while MacKenzie claims the same critics are people who, if they ever had a "popular idea", would have to "go and lie down in a dark room for half an hour". Both
have pointed to the huge commercial success of the Sun in this period and its establishment as Britain's top-selling newspaper, claiming that they are "giving
the public what they want". This conclusion is disputed by critics. John Pilger has said that a late-1970s edition of the Daily Mirror, which replaced the usual
celebrity and domestic political news items with an entire issue devoted to his own front-line reporting of the genocide in Pol Pot's Cambodia, not only outsold
The Sun on the day it was issued but became the only edition of the Daily Mirror to ever sell every single copy issued throughout the country, something never
achieved by The Sun.
</item 68>

<item 69>
Le Dauphiné libéré
Le Dauphiné libéré is a provincial daily French newspaper known for its emphasis on local news and events. The paper is published in Grenoble, France.
</item 69>

<item 70>
The Herald-Press (Harvey, North Dakota)
The Herald-Press is a weekly newspaper published in Harvey, North Dakota in the United States. It was founded in 1985 by Charles Eldredge, who merged the
"Harvey Herald" with the "Wells County Free Press" of Fessenden. Eldredge retired in 2001. The paper's circulation is around 2,100.
</item 70>

<item 71>
Capital Bars
Capital Bars plc (formerly known as Break for the Border Group plc) is an Irish leisure company based in Dublin. Its core business is the acquisition,
development and operation of bars, hotels and restaurants, all based in Dublin city centre. Brothers Desmond and Liam O'Dwyer control the company as Joint
Managing Directors. After acquiring Capital Bars in 2001, the O’Dwyers took the company private the following year.
</item 71>

<item 72>
News World India
News World India Launched August 2015 Owned by F7 Broadcast Pvt. Ltd. Picture format 4: 3 (576i, SDTV) Country India Language Hindi Broadcast area PAN India
Headquarters Film City, Noida, Uttar Pradesh Website (1) (2) (3) Availability Satellite Tata Sky Channel No. 525 Airtel Channel No. 324 Den Channel No. 312 (UP,
UK) Cable DigiCable Channel No. 225 (Mumbai, Maharashtra) InDigital Channel No 380 (Mum, MH) Den Channel No 326 (Mum, MH) JPR Digital Channel No. 185 (Mum, MH)
DIGI Space Channel No. 176 (Mum, MH) SSS Channel No. 172 (Mum, MH) Hathway Channel No. 226 (Mum, MH) Digicable Channel No. 205 (MP Bhopal) Digicable Channel No.
307 (Indore) Digicable Channel No. 225 (Jabalpur)
</item 72>

<item 73>
Joan Shorenstein
In 1985 Joan Shorenstein died of breast cancer and the following year, her parents donated $5 million to Harvard University to establish what is now known as
the Shorenstein Center on Media, Politics and Public Policy. It is currently run by the former Senior Vice President and Deputy Publisher of the "Los Angeles
Times," Nicco Mele.
</item 73>

<item 74>
Ukrainian Association of Press Publishers
The Ukrainian Association of Press Publishers is the first independent union of publishers in Ukraine, which declared its commitment to advocacy and support of
publishing business. The mission of UAPP is to unite publishers of newspapers and magazines in order to create newspaper market based on civilized principles
and develop the publishing business by lobbying the common interest and qualified service for every member of Association.
</item 74>

<item 75>
John Darling and Son
John Darling and Son was an Australian wheat merchant and flour milling company founded in Adelaide, South Australia, for many years the largest in Australia.
It was founded by John Darling Sr. (1831–1905), a businessman of Scottish origin, and Member of Parliament for 25 years. He was succeeded by his eldest son,
John Darling, Jr. (1852–1914), also a Member of Parliament, then by Harold Gordon Darling. It was registered as a private company in Victoria in 1953 with three
directors: Norman Darling, Leonard Darling, and Leonard Gordon Darling.
</item 75>

<item 76>
Tom Postilio
Tom Postilio is an American luxury real estate broker, television personality, and former professional singer. He is a broker at Douglas Elliman, the largest
real estate brokerage in the New York Metropolitan area and the fourth largest real estate company in the United States. He is known for brokering high-end
luxury real estate to a celebrity clientele and is a star of the HGTV reality television show "Selling New York".
</item 76>

<item 77>
De Krant
Maandblad de Krant (formerly de Hollandse Krant) is a monthly magazine for Dutch immigrants in Canada and the United States. Since April 2008 it has been
published by Mokeham Publishing Inc. First in Penticton, British Columbia, in 2013 the publishing firm relocated to Oakville, Ontario. Previously it was
published by the Timmer Publishing Company in Langley. Maandblad de Krant is also known to its readers as De Krant, which is Dutch for "the Newspaper". It is
printed in a tabloid newspaper format and is the only North American publication that caters to Dutch immigrants. De Krant has a monthly column in West Frisian,
covering a quarter page. It is the only publication in North America that publishes original material in the West Frisian language.
</item 77>

<item 78>
Richmond, Virginia
The Richmond Times-Dispatch, the local daily newspaper in Richmond with a Sunday circulation of 120,000, is owned by BH Media, a subsidiary of Warren Buffett's
Berkshire Hathaway company. Style Weekly is a standard weekly publication covering popular culture, arts, and entertainment, owned by Landmark Communications.
RVA Magazine is the city's only independent art music and culture publication, was once monthly, but is now issued quarterly. The Richmond Free Press and the
Voice cover the news from an African-American perspective.
</item 78>

<item 79>
Nieuwsblad van het Noorden
The Nieuwsblad van het Noorden (; "Newspaper of the North") is a former regional daily newspaper from the city of Groningen in the Netherlands. It was published
from 1888 to 2002, when it was merged with the "Groninger Dagblad" and the "Drentse Courant" into the "Dagblad van het Noorden", which published its first
edition on 2 April 2002.
</item 79>

<item 80>
Vasant Dhar
Vasant Dhar is a professor at the Stern School of Business and the Center for Data Science at New York University, former Editor-in-Chief of the journal "Big
Data." and the founder of SCT Capital, one of the first machine-learning-based hedge funds in New York City in the 90s.
</item 80>

<item 81>
Kyunghyang Shinmun
The Kyunghyang Shinmun or Kyonghyang Sinmun is a major daily newspaper published in South Korea. It is based in Seoul. The name literally means "Urbi et Orbi
Daily News".
</item 81>

<item 82>
Bob Cesca
Bob Cesca (born July 12, 1971) is an American director, producer, writer, actor, blogger and political commentator. He is the Managing Editor of "The Daily
Banter", a news and opinion site founded by Ben Cohen, where he also writes a daily political column. He's also a regular contributor for "Salon.com".
</item 82>

<item 83>
Le Soir
Le Soir (, "The Evening") is a French-language daily Belgian newspaper. Founded in 1887 by Emile Rossel, it was intended as a politically-independent and
traditionally Liberal source of news. It is one of the most popular Francophone newspapers in Belgium, competing with "La Libre Belgique", and since 2005 has
appeared in Berliner format. It is owned by Rossel & Cie, which also owns several Belgian news outlets and the French paper "La Voix du Nord".
</item 83>

<item 84>
Journal de l'île de La Réunion
Journal de l'île de La Réunion is a daily, French-language newspaper published in Réunion, a French overseas department. The newspaper, which was founded in
1951 is headquartered in Saint-Denis, Réunion, is owned by Groupe Hersant Média. There are four competing newspapers in Réunion.
</item 84>

<item 85>
John W. Henry
John William Henry II (born September 13, 1949) is an American businessman and investor and the founder of John W. Henry & Company, an investment management
firm. He is the principal owner of The Boston Globe, the Boston Red Sox and Liverpool Football Club and co-owner of Roush Fenway Racing. In March 2006, Boston
Magazine estimated Henry's net worth at $1.1 billion but noted that his company had recently experienced difficulties. In November 2012, the company announced
that it would stop managing clients' money by the end of the year, and Henry confirmed that total assets under the firm's management had fallen from $2.5
billion in 2006 to less than $100 million as of late 2012. As of July 2017, Forbes estimated his net worth to be $2.6 billion.
</item 85>

<item 86>
David Endt
David Endt (born 6 May 1954) is a Dutch sports journalist, author and columnist. From 1997 to June 2013 he was the team manager of Ajax before Technical
Director Edwin van der Sar expressed that his services would no longer be required within the club.
</item 86>

<item 87>
Roy MacSkimming
Born in Ottawa, Ontario and educated at the University of Toronto, MacSkimming broke into book publishing in 1964 at Clarke, Irwin and later co-founded New
Press, one of Canada's leading small presses of the 1970s. He has been books editor and literary columnist at "The Toronto Star", and has contributed to a
number of newspapers and periodicals, including "The Globe and Mail", "The Ottawa Citizen", "Maclean's" and "Saturday Night". MacSkimming has served as
publishing officer with the Canada Council for the Arts, and policy director of the Association of Canadian Publishers.
</item 87>

<item 88>
Martin Lee Ka-shing
Martin Lee Ka-shing (born 1971) is the co-chairman of Henderson Land Development, one of the largest property developers in Hong Kong, and the Hong Kong and
China Gas Company Limited.
</item 88>

<item 89>
Ypsilanti Courier
The Ypsilanti Courier is a weekly newspaper based in Ypsilanti, Michigan. The Ypsilanti Courier is part of Heritage Newspapers, a conglomerate of weekly
newspapers in Washtenaw County owned by 21st Century Media, part of Digital First Media. The newspaper provides news, life, sports and entertainment news from
Ypsilanti and Washtenaw County, Michigan.
</item 89>

<item 90>
The Astronomical Journal
The Astronomical Journal (often abbreviated "AJ" in scientific papers and references) is a peer-reviewed monthly scientific journal owned by the American
Astronomical Society and currently published by IOP Publishing. It is one of the premier journals for astronomy in the world. Until 2008, the journal was
published by the University of Chicago Press on behalf of the American Astronomical Society. The reasons for the change were given by the society as the desire
of the University of Chicago Press to revise its financial arrangement and their plans to change from the particular software that had been developed in-house.
The other two publications of the society, the "Astrophysical Journal" and its supplement series, followed in January 2009.
</item 90>

<item 91>
Dominion Enterprises
Dominion Enterprises is a Norfolk, Virginia-based media and information services company for the automotive, real estate, and travel industries. It has Internet
and printed media operations. Dominion Enterprises was established in September 2006 by Landmark Media Enterprises (formerly Landmark Communications), following
a division of assets of its predecessor company, Trader Publishing, between shared owners Landmark and Cox Enterprises. In September 2017, Dominion Enterprises
sold ForRent.com to CoStar Group for $350 million in cash and $35 million worth of stock. In May 2017, Dominion Domains, division of Dominion Enterprises,
launched new website servicing the domain name industry.
</item 91>

<item 92>
New York City
The television industry developed in New York and is a significant employer in the city's economy. The three major American broadcast networks are all
headquartered in New York: ABC, CBS, and NBC. Many cable networks are based in the city as well, including MTV, Fox News, HBO, Showtime, Bravo, Food Network,
AMC, and Comedy Central. The City of New York operates a public broadcast service, NYCTV, that has produced several original Emmy Award-winning shows covering
music and culture in city neighborhoods and city government.
</item 92>

<item 93>
José Ortega Spottorno
José Ortega Spottorno (November 13, 1916 – February 18, 2002) was a Spanish journalist and publisher. Born in Madrid to famous philosopher José Ortega y Gasset
and Rosa Spottorno Topete, José Ortega Spottorno was the founder of affordable paperback publishing firm Alianza Editorial and the Spanish daily newspaper "El
País", which quickly became the bestselling Spanish newspaper, a crown it holds to this day. He was survived by his wife, Simone Ortega, and three children, one
of whom works as a journalist for "El País".
</item 93>

<item 94>
The Daily News (Palo Alto)
The Daily News, originally the Palo Alto Daily News, is a free newspaper owned by MediaNews Group and located in Menlo Park. It was formerly published seven
days a week and at one point had a circulation of 67,000 (a figure that included five zoned editions which no longer exist). The "Daily News" is distributed in
red newspaper racks and in stores, coffee shops, restaurants, schools and major workplaces. As of April 7, 2009 the paper ceased to be published as "The Palo
Alto Daily News" and was consolidated with other San Francisco Peninsula "Daily News" titles; it published five days a week, Tuesday through Saturday. Weekday
editions were delivered to selected homes. While continuing to publish daily online, "The Daily News" cut its print edition back to three days a week in 2013,
and one day a week in 2015.
</item 94>

<item 95>
CNBC Tonight
CNBC Tonight is a weeknight business news programme broadcast live from 1800 - 2000 HK/SG/TWN time on CNBC Asia from 16 February 2005 to 16 December 2005. It
took the timeslot vacated by 3 former CNBC Asia programmes, "Business Center", "The Asian Wall Street Journal" and "e". The two-hour programme combined the mix
of Asian and global news headlines, corporate news and personal finance. It also featured upscale lifestyle features on travel, health, food and leisure. CNBC
Tonight was co-hosted by May Lee and Teymoor Nabili.
</item 95>

<item 96>
Dark Castle Entertainment
Dark Castle Entertainment is an American film production label and a division of Silver Pictures, a production house formerly affiliated with Warner Bros. It
was formed in 1999 by Joel Silver, Robert Zemeckis, and Gilbert Adler. Susan Downey was the Vice President of Development until February 2009, a term running
congruent to her tenure as a VP of Production at parent company Silver Pictures.
</item 96>

<item 97>
Zena Tsarfin
Zena Tsarfin graduated with dual degrees in journalism and political science from Brooklyn College. While attending college, she entered the publishing industry
at 19 as an intern for the magazine "High Times". She later returned to "High Times", serving as the magazine's managing editor until 2001 and then again from
March 2006 to January 2007. From 2014–2016, Tsarfin was"High Times"' director of digital media.
</item 97>

<item 98>
Sør-Trøndelag (newspaper)
Sør-Trøndelag is a local online and print newspaper published in Orkanger, Norway. It covers the municipalities of Orkdal, Skaun, Agdenes, Snillfjord, Hemne,
Meldal og Rennebu in Sør-Trøndelag and Rindal. Published in tabloid format, the newspaper had a circulation of 6,805 in 2013. The newspaper is owned by Polaris
Media. It has five weekly issues, on Mondays through Saturdays. The newspaper was founded in 1908 as Søndre Trondhjems Amtstidende.
</item 98>

<item 99>
Tundra Publishing
Tundra Publishing was a Northampton, Massachusetts-based comic book publisher founded by Kevin Eastman in 1990. The company was founded to provide a venue for
adventurous, creator-owned work by talented cartoonists and illustrators. Its publications were noted in the trade for their high production values, including
glossy paper stock, full-color printing, and square binding. Tundra was one of the earlier creator-owned companies, before the formation of Image Comics and
Dark Horse Comics' Legends imprint.
</item 99>

<item 100>
Abraham & Straus
BULLET::::- 1900's - Federated Department Stores, Inc. was formed in 1900 as a holding company by several family-owned department stores, including Abraham &
Straus, F&R Lazarus & Co. (along with its Cincinnati-based subsidiary, Shillito's), and Filene's of Boston. Corporate offices established in Columbus, Ohio,
later moved to Cincinnati. In 1992, Federated Department Stores merges with Allied Stores Corporation. The A&S and Jordan Marsh divisions were consolidated,
forming the A&S/Jordan Marsh division, headquartered in Brooklyn, NY. Early in the new year, Macy's files for bankruptcy protection under Chapter 11. In 1994
the Federated Department Stores acquired the now bankrupt R.H. Macy & Company and combines Macy's, headquartered in New York City, with A&S/Jordan Marsh. In
1995, the name Abraham & Straus is dropped in favor of the more widely known name Macy's, and Macy's East is formed. Other A&S locations were converted to
Stern's.
</item 100>
=== END ITEM id=41e188c39d6d39c4 ===

=== ITEM id=bbbf26e4859b9311 ===
Gold sentences and facts:
Sentence 0: Darlings is the second solo album by Broken Social Scene co-founder Kevin Drew. It was released on March 18, 2014.
  Fact 0.0: Darlings is the second solo album by Broken Social Scene co-founder Kevin Drew.
  Fact 0.1: Darlings was released on March 18, 2014.
Sentence 1: Kevin Drew (born September 9, 1976) is a Canadian musician and songwriter who, together with Brendan Canning, founded the expansive Toronto baroque-pop collective Broken Social Scene. He was also part of the lesser-known KC Accidental, which consisted of Drew and Charles Spearin, another current member of Broken Social Scene.
  Fact 1.0: Kevin Drew (born September 9, 1976) is a Canadian musician and songwriter.
  Fact 1.1: Kevin Drew, together with Brendan Canning, founded the expansive Toronto baroque-pop collective Broken Social Scene.
  Fact 1.2: Kevin Drew was also part of the lesser-known KC Accidental.
  Fact 1.3: KC Accidental consisted of Kevin Drew and Charles Spearin.
  Fact 1.4: Charles Spearin is another current member of Broken Social Scene.
Sentence 2: The Toronto Coach Terminal is the central bus station for inter-city services in Toronto, Ontario, Canada. It is located at 610 Bay Street, in the city's Downtown. The terminal is owned by Toronto Coach Terminal Inc., a wholly owned subsidiary of the Toronto Transit Commission (TTC). The TTC managed the station directly until July 8, 2012, when it was leased out in its entirety to bus lines Coach Canada and Greyhound Canada for $1.2 million annually. Opened in 1931 as the Gray Coach Terminal, the Art Deco style terminal was home base for Gray Coach, an interurban bus service then owned by the TTC. It replaced an earlier open air terminal, Gray Line Terminal.
  Fact 2.0: The Toronto Coach Terminal is the central bus station for inter-city services in Toronto, Ontario, Canada.
  Fact 2.1: The Toronto Coach Terminal is located at 610 Bay Street in the city's Downtown.
  Fact 2.2: The Toronto Coach Terminal is owned by Toronto Coach Terminal Inc.
  Fact 2.3: Toronto Coach Terminal Inc. is a wholly owned subsidiary of the Toronto Transit Commission (TTC).
  Fact 2.4: The TTC managed the station directly until July 8, 2012.
  Fact 2.5: On July 8, 2012, the TTC leased the station in its entirety to bus lines Coach Canada and Greyhound Canada.
  Fact 2.6: The station was leased to Coach Canada and Greyhound Canada for $1.2 million annually.
  Fact 2.7: The Toronto Coach Terminal opened in 1931 as the Gray Coach Terminal.
  Fact 2.8: The Art Deco style terminal was the home base for Gray Coach.
  Fact 2.9: Gray Coach was an interurban bus service then owned by the TTC.
  Fact 2.10: The Gray Coach Terminal replaced an earlier open-air terminal, Gray Line Terminal.

Retrieved items:
<item 1>
Montclair-Boonton Line
Trains along the Montclair-Boonton Line heading eastward usually originate at Hackettstown, Mount Olive, Lake Hopatcong, Dover, or Montclair State University,
bound for either Hoboken Terminal or New York Penn Station.
</item 1>

<item 2>
Teri Byrne
Byrne grew up in Atlanta and spent a lot of time in the stables in which her father raised Arabian horses. She devoted much of her time to speaking out against
cruelty to animals and the inhumane treatment of greyhounds and saddlebred horses. Byrne later graduated from Arizona State University with Honors in
Communication.
</item 2>

<item 3>
Durham Bulls
The Durham Bulls are a professional minor league baseball team that currently plays in the International League. The Bulls play their home games at Durham Bulls
Athletic Park in the downtown area of Durham, North Carolina. Durham Bulls Athletic Park is often called the "DBAP" or "D-Bap". The Bulls are the Triple-A
affiliate of the Tampa Bay Rays. Established in 1902 as the Durham Tobacconists and disbanded many times over the years, the Bulls became internationally famous
following the release of the 1988 movie "Bull Durham" starring Kevin Costner, Tim Robbins, and Susan Sarandon.
</item 3>

<item 4>
Darlings (Kevin Drew album)
Darlings is the second solo album by Broken Social Scene co-founder Kevin Drew. It was released on March 18, 2014.
</item 4>

<item 5>
Philadelphia
Philadelphia is also a major hub for Greyhound Lines, which operates 24-hour service to points east of the Mississippi River. Most of Greyhound's services in
Philadelphia operate to/from the Philadelphia Greyhound Terminal, located at 1001 Filbert Street in Center City Philadelphia. In 2006, the Philadelphia
Greyhound Terminal was the second busiest Greyhound terminal in the United States, after the Port Authority Bus Terminal in New York. Besides Greyhound, six
other bus operators provide service to the Center City Greyhound terminal: Bieber Tourways, Capitol Trailways, Martz Trailways, Peter Pan Bus Lines, Susquehanna
Trailways, and the bus division for New Jersey Transit. Other services include Megabus and Bolt Bus.
</item 5>

<item 6>
Melbourne
The Melbourne rail network has its origins in privately built lines from the 1850s gold rush era, and today the suburban network consists of 209 suburban
stations on 16 lines which radiate from the City Loop, a partially underground metro section of the network beneath the Central Business District (Hoddle Grid).
Flinders Street Station is Melbourne's busiest railway station, and was the world's busiest passenger station in 1926. It remains a prominent Melbourne landmark
and meeting place. The city has rail connections with regional Victorian cities, as well as direct interstate rail services to Sydney and Adelaide and beyond
which depart from Melbourne's other major rail terminus, Southern Cross Station in Spencer Street. In the 2013–2014 financial year, the Melbourne rail network
recorded 232.0 million passenger trips, the highest in its history. Many rail lines, along with dedicated lines and rail yards are also used for freight. The
Overland to Adelaide departs Southern Cross twice a week, while the XPT to Sydney departs twice a day.
</item 6>

<item 7>
Darling Scarp
The Darling Scarp, also referred to as the Darling Range or Darling Ranges, is a low escarpment running north-south to the east of the Swan Coastal Plain and
Perth, Western Australia. The escarpment extends generally north of Bindoon, to the south of Pemberton. The adjacent Darling Plateau goes easterly to include
Mount Bakewell near York and Mount Saddleback near Boddington. It was named after the Governor of New South Wales Lieutenant-General Ralph Darling.
</item 7>

<item 8>
Stansted Transit
Stansted Transit Buses Ltd was a bus operating company based in Braintree, with an outstation at Saffron Walden, United Kingdom.
</item 8>

<item 9>
America's Got Talent
During seasons one through six (2006 -- 11), the live shows were filmed at Stage 36 of CBS Television City in Los Angeles. In season seven (2012), the live
shows were held at the New Jersey Performing Arts Center in Newark. From seasons eight through ten (2013 -- 15), live performances were held at Radio City Music
Hall in New York. From season eleven (2016) onwards the live shows are being held at the Dolby Theatre.
</item 9>

<item 10>
Darlington County, South Carolina
Darlington County is a county in the U.S. state of South Carolina. As of 2016, its estimated population was 67,234. Its county seat is Darlington. Hartsville is
the largest city in the county. Darlington County is home to the Darlington Raceway, which hosts the annual NASCAR Southern 500. Darlington County is also home
to Coker College in Hartsville. Darlington County was named by an act in March 1785.
</item 10>

<item 11>
PD-4501 Scenicruiser
The GMC PD-4501 Scenicruiser, manufactured by General Motors for The Greyhound Corporation, was a three-axle monocoque two-level coach used by Greyhound from
July 1954 into the mid-70's. 1,001 were made between 1954 and 1956.
</item 11>

<item 12>
Dareton, New South Wales
Dareton is a town in the far west of New South Wales, Australia. The town is located on the Silver City Highway, 1,025 kilometres west of the state capital,
Sydney and 20 kilometres from the regional centre, Mildura, across the border in Victoria. Part of the Wentworth Shire local government area, at the , Dareton
had a population of 516.
</item 12>

<item 13>
Darlington United Methodist Church
Darlington United Methodist Church is located in Darlington, Maryland. It is a pre Civil War structure, built in 1852, with white siding, large windows, and
many historically original architecture. It is a church within the Baltimore Washington Conference of the United Methodist Church. It is also one of two
churches part of the Darlington Methodist Charge, the other being Dublin United Methodist Church in Street, Maryland. Prior to July 2014, the church shared
pastors with Rock Run United Methodist Church, located in nearby Level, Maryland. There was a third sister church, Thomas Run Church which closed its doors in
1945.
</item 13>

<item 14>
Driving Miss Daisy (play)
Character 1987 Off - Broadway cast 1st National Tour cast 2nd National Tour cast 1989 Film cast Original West End cast 2010 Broadway cast West End revival cast
Australian Tour Cast Daisy Werthan Dana Ivey Julie Harris Rosemary Prinz Jessica Tandy Wendy Hiller Vanessa Redgrave Angela Lansbury Hoke Coleburn Morgan
Freeman Brock Peters Ted Lange Morgan Freeman Clarke Peters James Earl Jones Boolie Werthan Ray Gill Stephen Root Fred Sanders Dan Aykroyd Barry Foster Boyd
Gaines
</item 14>

<item 15>
New York City
New York City's public bus fleet is the largest in North America, and the Port Authority Bus Terminal, the main intercity bus terminal of the city, serves 7,000
buses and 200,000 commuters daily, making it the busiest bus station in the world.
</item 15>

<item 16>
Walk on the Wild Side (Lou Reed song)
The lyrics, describing a series of individuals and their journeys to New York City, refer to several of the regular ``superstars ''at Andy Warhol's New York
studio, the Factory, namely Holly Woodlawn, Candy Darling, Joe Dallesandro, Jackie Curtis and Joe Campbell (referred to in the song by his nickname Sugar Plum
Fairy). Candy Darling was also the subject of Reed's earlier song for The Velvet Underground,`` Candy Says''.
</item 16>

<item 17>
José Antunes Sobrinho
In the original city plan, the interstate buses should also stop at the Central Station. Because of the growth of Brasília (and corresponding growth in the bus
fleet), today the interstate buses leave from the older interstate station (called Rodoferroviária), located at the western end of the Eixo Monumental. The
Central Bus Station also contains a main metro station. A new bus station was opened in July 2010. It is on Saída Sul (South Exit) near Parkshopping Mall and
with its metro station, and it's also an inter-state bus station, used only to leave the Federal District.
</item 17>

<item 18>
L.A. Guns
L.A. Guns are an American hard rock band from Los Angeles, California, formed in 1983. As of 2017, the lineup consists of Phil Lewis (lead vocals, rhythm
guitar), Tracii Guns (guitar), Michael Grant (guitar), Johnny Martin (bass, backing vocals) and Shane Fitzgibbon (drums). The first incarnation of the group was
formed by Tracii Guns in 1983 and merged with fellow Los Angeles group Hollywood Rose to form Guns N 'Roses in 1984. In 1985, the group was reformed by Guns and
singer Paul Black adding Mick Cripps and Nickey Alexander. Black would soon be replaced by former Girl singer Phil Lewis while former Faster Pussycat bassist
Kelly Nickels was added to the group. Later, Alexander would be replaced by former W.A.S.P. drummer Steve Riley with this being known as the ``classic lineup
''of L.A. Guns. They achieved moderate chart success in the late 1980s and early 1990s. However, the group went through numerous lineup changes (with Riley
being the most consistent member) and failed to regain mainstream attention.
</item 18>

<item 19>
Darlings of the Gods
Darlings of the Gods is a 1989 Australian mini series about the 1948 trip to Australia by Laurence Olivier and Vivien Leigh and the Old Vic Company, where
Olivier and Leigh met Peter Finch.
</item 19>

<item 20>
Toronto Coach Terminal
The Toronto Coach Terminal is the central bus station for inter-city services in Toronto, Ontario, Canada. It is located at 610 Bay Street, in the city's
Downtown. The terminal is owned by Toronto Coach Terminal Inc., a wholly owned subsidiary of the Toronto Transit Commission (TTC). The TTC managed the station
directly until July 8, 2012, when it was leased out in its entirety to bus lines Coach Canada and Greyhound Canada for $1.2 million annually. Opened in 1931 as
the Gray Coach Terminal, the Art Deco style terminal was home base for Gray Coach, an interurban bus service then owned by the TTC. It replaced an earlier open
air terminal, Gray Line Terminal.
</item 20>
=== END ITEM id=bbbf26e4859b9311 ===
