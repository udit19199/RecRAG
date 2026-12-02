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

=== ITEM id=66b819ce0544919b ===
Gold sentences and facts:
Sentence 0: Paul Clyne was the District Attorney of Albany County, New York from January 2001 through December 2004.
  Fact 0.0: Paul Clyne was the District Attorney of Albany County, New York.
  Fact 0.1: Paul Clyne held this office from January 2001.
  Fact 0.2: Paul Clyne held this office through December 2004.
Sentence 1: P. David Soares (born October 26, 1969, Brava, Cape Verde) is the Albany County, N.Y. District Attorney.
  Fact 1.0: P. David Soares was born on October 26, 1969.
  Fact 1.1: P. David Soares was born in Brava, Cape Verde.
  Fact 1.2: P. David Soares is the District Attorney of Albany County, New York.

Retrieved items:
<item 1>
Dave Hemingway
Dave Hemingway (born David Robert Hemingway, 20 September 1960) is an English musician and songwriter, and was a vocalist for the Hull-based band The Beautiful
South until they disbanded in 2007.

 Previously he had been a member of The Housemartins.
</item 1>

<item 2>
City Cruises
City Cruises is a public limited company that operates scheduled public sightseeing cruises on the River Thames in London, serving Westminster, London Eye,
Tower and Greenwich piers every day throughout the year.

 It operates the services mainly using purpose-built wheelchair-accessible 'RiverLiner' vessels, which have a large open top deck and enclosed lower saloon with
panoramic windows and bars, backed up by some ex-Paris single-deck conservatory-style sightseeing boats.

 The company also owns a number of other boats with which it provides a variety of private charter and waterage services on the River Thames.

 City Cruises owns the London Showboat brand, under which it operates an evening dinner, cabaret and dance cruise from Westminster Pier throughout the year, and
also owns and operates the Restaurant Ship Hispaniola, which is permanently moored alongside Victoria Embankment close to Embankment Underground station in
central London.
</item 2>

<item 3>
David Soares
P. David Soares (born October 26, 1969, Brava, Cape Verde) is the Albany County, N.Y. District Attorney.

 He is a Democrat.
</item 3>

<item 4>
Doug Clifford
Douglas "Cosmo" Clifford (born April 24, 1945 in Palo Alto, California) is an American drummer, best known as a founding member of Creedence Clearwater Revival.

 After the group dissolved in the early 1970s, Clifford released a solo album and later joined CCR bassist Stu Cook in the Don Harrison Band.

 In 1995, Clifford and Cook formed the band Creedence Clearwater Revisited, performing live versions of Creedence Clearwater Revival songs.
</item 4>

<item 5>
Myron (duo)
Myron is a Swiss pop-rock duo based singing in English language and made up of lead singer Emanuel "Manu" Gut (also widely known by his stage name Manu-L) and
songwriter, guitarist and bass player Chris Haffner.

 The two met while working as studio musicians and they formed the band in 2003, in Basel, Switzerland.

 The band signed with Columbia Records of Sony BMG in 2007, and has released four albums and a number of singles that charted in Switzerland, with the single
"One Step Closer" being their biggest hit.

 The duo's sound is primarily soft contemporary rock with a definite melodic twist, and soul and pop/country influences.

 The duo that performs its concerts with a full live band including drummer, guitarist and keyboardist is signed to the Columbia Records label, part of Sony
Music Entertainment.
</item 5>

<item 6>
Paul Clyne
Paul Clyne was the District Attorney of Albany County, New York from January 2001 through December 2004.

 A graduate of Albany Law School, he spent about 14 years as an assistant district attorney, before he was tapped by local politicians to replace the retiring
District Attorney, Sol Greenberg.

 He was defeated for re-election by David Soares, first in the Democratic Party primary election in September 2004, and then in the general election in November
2004, in which he ran on an independent line.

 After a stint teaching at the New York Prosecutors Institute, he went into private practice as a criminal defense attorney in 2007, with an office in Albany,
New York.
</item 6>

<item 7>
Skip Bolen
Skip Bolen is a Southern photographer of musicians, architecture, lifestyle and the culture of New Orleans.

 Born in Lafayette, Louisiana, he moved to New Orleans where he began his publishing career as a designer and art director.

 After moving to New York City, he began working at "House & Garden," renamed "HG," as Senior Designer in January 1988 with Anna Wintour and Alexander Liberman
at Condé Nast Publications.

 Spending evenings in jazz clubs, he began photographing jazz musicians in New York City and often when he regularly returned to New Orleans.

 After three years at Condé Nast Publications in New York City, he returned to New Orleans to pursue his jazz photography full-time.

 In 1998, he moved to Los Angeles where he became art director of House of Blues for seven years while photographing at night and weekends.

 He continued photographing jazz musicians and had his first major solo exhibition at the Jazz Bakery in Los Angeles on August 9, 2002.

 On July 4, 2006, he returned to New Orleans to pursue photography full-time documenting the recovery and rebuilding of New Orleans since Hurricane Katrina,
documenting the jazz scene, night-time photography and other photographic projects.
</item 7>

<item 8>
Clinton Walker
Clinton Walker (born 1957) is an Australian writer, best known for his works on popular music but with a broader interest in social and cultural history and
theory.

 Sydney's "Sun-Herald" has called him "our best chronicler of Australian grass-roots culture."

 He has always been ahead of the curve.

 As "Rhythms" magazine said in 2015, "Like many of Walker’s projects, "Buried Country" was at least a decade ahead of its time," and as such he is remarkable as
a critic who has exerted a pro-active impact on Australian music and its development; groundbreaking books like "Inner City Sound" (1981) and "Buried Country"
(2000) especially have informed and inspired successive generations of musicians.

 Similarly, while he found best-selling success as Bon Scott's biographer, Walker's non-music books like "Football Life" (1998) and "Golden Miles" (2005) have
innovatively offered an appreciation of subjects hitherto hardly deemed worthy of serious consideration.
</item 8>

<item 9>
Scott Treleaven
Scott Treleaven is a Canadian artist whose work employs a variety of media including collage, film, video, drawing, photography and installation.
</item 9>

<item 10>
Augustus Nicodemus Lopes
"The Rev. Dr." Augustus Nicodemus Gomes Lopes, born in Paraíba, Brazil, is a Presbyterian minister, Calvinist theologian, writer and professor.

 He was Chancellor of Mackenzie Presbyterian University from 2003 to 2013.

 He is considered one of the greatest Brazilian conservative theologians.

 He is married to Hendrika Hermina Schalkwijk Lopes and has four children.
</item 10>

<item 11>
Paul Soniat
Paul Soniat is the Director of the New Orleans City Park Botanical Gardens.

 He was born at the old Touro Hospital in New Orleans.

 His family has been in New Orleans since 1727 and he grew up and later lived on the street bearing his family name.

 Paul is a self-taught piano player, and has released two CDs, absorbing the sights, sounds, and flavor of New Orleans.

 His first CD, titled "Born in New Orleans", was released in April 2005.

 His second CD was released after Hurricane Katrina hit the Gulf coast and the New Orleans' levees failed.

 This second CD is appropriately titled "Below the Water Line".
</item 11>

<item 12>
Richard Pleasance
Richard Arnold Pleasance is an Australian rock musician and producer.

 He was a founding member of Boom Crash Opera on guitar, bass guitar, vocals and as a songwriter in 1985; they released three albums before Pleasance left in
1992.

 Their hit Australian Recording Industry Association (ARIA) singles, "Great Wall" (No. 5, 1986) and "Onion Skin" (No. 11, 1989) were co-written by Pleasance,
who also co-produced their second album, "These Here Are Crazy Times" (No. 10, 1989).

 His debut solo release, "Galleon" received four nominations at the ARIA Music Awards for 1992.

 Pleasance composed the theme music for Australian television series, "SeaChange" (1998–2001), for 2006 feature film "Kenny" and more recently he composed the
theme music for the prison drama series "Wentworth".

 Pleasance is married to Michelle and, as from May 2009, he was living in Hepburn Springs, Victoria where he has a recording studio.
</item 12>

<item 13>
Two Rivers Press
Two Rivers Press is an independent publishing house, based in the English town of Reading.

 Two Rivers Press was founded in 1994 by Peter Hay (1951–2003), a local artist.

 Its name reflects his enthusiasm for the town and its two rivers, the Kennet and the Thames, and its intention to explore "the place where art and history
meet".

 The name also gives a clue to the origins of the company in the, ultimately successful, opposition to Reading's proposed "Cross-Town Route", a road scheme that
would have seriously impacted the point at which the two rivers meet.
</item 13>

<item 14>
Peter Sloly
Peter John M. Sloly, {'1': ", '2': ", '3': ", '4': "} (born 5 August 1966) is a former Deputy Chief of the Toronto Police Service (Divisional Policing Command
and Operational Support Command 2009-2016) and was a member of the Toronto Police for 27 years.

 He is also a former soccer player who earned 1 cap for the Canadian national side in 1985.

 He attended McMaster University, and after retiring as a player became a police officer eventually rising to the position of deputy chief on 22 September 2009.

 In 2015, he was considered a serious candidate to succeed Bill Blair as Chief of Police but was passed over in favour of Mark Saunders.
</item 14>

<item 15>
Laurent Manrique
Laurent Manrique (born March 30, 1966) is a French restaurateur and Michelin-starred chef.

 Currently overseeing projects in New York and San Francisco, Laurent has extensive professional experience in both locales.

 He was the Corporate Executive Chef of Aqua, an upscale seafood restaurant in San Francisco, where he earned 2 Michelin stars in 2006, the first time Michelin
came to the San Francisco Bay Area, and again in 2007 and 2008.

 Upon his departure in 2009, the restaurant lost its Michelin status.

 For several years, he has overseen the Cafe de la Presse, located on the corner of Bush Street and Grant Avenue, as well as two wine bars: Blanc et Rouge and
Rouge and Blanc.

 In New York, he recently opened Millesime, a seafood brasserie in the Carlton Hotel.
</item 15>

<item 16>
Câmara de Lobos
Câmara de Lobos (] ; literally, Portuguese: "chamber of the sealions" ) is a municipality, parish and town in the south-central coast of the island of Madeira.

 Technically a suburb of the much larger capital city of Funchal, it is one of the larger population centres and an extension of the Funchal economy.
</item 16>

<item 17>
South Liverpool F.C.
South Liverpool Football Club is a football club based in Liverpool, England, founded as a phoenix club of a club of the same name.

 They are currently members of the West Cheshire League Division One and play at Jericho Lane in Otterspool.

 The club's colours are white shirts, black shorts and red socks.
</item 17>

<item 18>
Kinetic Records
Kinetic Records was a New York City-based record label founded by Steve Lau (founding member of Sire Records act the Ocean Blue), that launched the careers of
artists and DJs such as Paul Oakenfold, BT, Ray Munns, Deepsky, Kosheen, Tilt, Timo Maas, Grace, Sandra Collins, Billy Thermal, Binary Finary, and Shpongle.

 Other successful artists on the label included Ash, Sasha and John Digweed, South, Faithless, DJ DAN, LTJ Bukem, Dario G, Luomo, Infected Mushroom, Max Graham,
Dave Ralph Music Instructor, and Hybrid.

 It was also well known for its Tranceport series, of which Paul Oakenfold's first installment is considered to be the breakthrough record for the trance genre
with the highest sales of any mix compilation.

 The release of Sasha's Airdrawndagger and Sasha and Digweed's mix compilation "Communicate" were also big releases for the label.

 Kinetic was the exclusive distributor of the Perfecto label in the US as well as the Another Late Night compilation series, which featured Howie B., Fila
Brazillia, and Rae and Christian.
</item 18>

<item 19>
Stewart Spiers
Stewart Spiers was a small but innovative firm of plane-makers in Scotland, founded first of all in Ayr in Ayrshire and continuing under the registered name of
Stewart Speirs Ltd ["sic"] in Paisley, Renfrewshire, from c. 1933 until its demise in the mid to late 1930s.

 Like the Glasgow firm of Alexander Mathieson & Sons, Spiers benefited hugely from the thriving industries on the Firth of Clyde in the latter half of the
nineteenth century.
</item 19>

<item 20>
Dundee Canal
The Dundee Canal was an industrial canal in Clifton and Passaic in Passaic County, New Jersey.

 It was built between 1858 and 1861 and ran parallel to the Passaic River.

 It supplied hydropower and water for manufacturing.

 There was interest by some members of the business community to modify the canal to support navigational uses, but the canal was never used for that purpose.
</item 20>
=== END ITEM id=66b819ce0544919b ===

=== ITEM id=424751e9c5519d9b ===
Gold sentences and facts:
Sentence 0: Central London Property Trust Ltd v High Trees House Ltd ( 1947 ) KB 130 ( or the High Trees case ) is an English contract law decision in the High Court . It reaffirmed and extended the doctrine of promissory estoppel in contract law in England and Wales . However , the most significant part of the judgment is obiter dicta as it relates to hypothetical facts ; that is , the landlord did not seek repayment of the full wartime rent .
  Fact 0.0: Central London Property Trust Ltd v High Trees House Ltd is cited as (1947) KB 130.
  Fact 0.1: Central London Property Trust Ltd v High Trees House Ltd is also called the High Trees case.
  Fact 0.2: Central London Property Trust Ltd v High Trees House Ltd is an English contract law decision in the High Court.
  Fact 0.3: The decision reaffirmed the doctrine of promissory estoppel in contract law in England and Wales.
  Fact 0.4: The decision extended the doctrine of promissory estoppel in contract law in England and Wales.
  Fact 0.5: The most significant part of the judgment is obiter dicta.
  Fact 0.6: The obiter dicta relates to hypothetical facts.
  Fact 0.7: In the hypothetical facts, the landlord did not seek repayment of the full wartime rent.

Retrieved items:
<item 1>
The Stanley Hotel
The layout was also determined by air circulation . The window at the top of the grand stair provides a pleasant breeze across the lobby , French doors in the
state rooms open onto shaded verandas and the two curving staircases connecting the guest corridors prevent stagnant air in the upper floors . Although the
hotel was finally updated with central heating in 1983 , guests still depend on Rocky Mountain breezes for cooling in the summer . Also completed in 1983 , the
hotel 's service tunnel connects the basement level to the staff entrance . It is cut directly through the granite on which the hotel sits . Concert hall ( edit
) The concert hall , east of the hotel , was built by Stanley in 1909 with the assistance of Henry `` Lord Cornwallis '' Rogers , the same architect who
designed his summer cottage . According to popular legend , it was built as a gift for Flora Stanley who was an avid pianist despite her failing eyesight . The
interior is decorated in the same manner as the smaller music room and somewhat resembles that of the Boston Symphony Hall ( McKim , Mead & White , 1900 ) with
which the Stanleys may have been familiar .
</item 1>

<item 2>
Central London Property Trust Ltd v High Trees House Ltd
In such cases the courts have said that the promise must be honoured . The cases to which I particularly desire to refer are : Fenner v. Blake ( 1900 ) 1 Q.B.
426 , In re Wickham ( 1917 ) 34 T.L.R. 158 , Re William Porter & Co. , Ld. ( 1937 ) 2 All E.R. 361 and Buttery v. Pickard ( 1946 ) W.N. 25 . As I have said they
are not cases of estoppel in the strict sense . They are really promises - promises intended to be binding , intended to be acted on , and in fact acted on .
Jorden v. Money ( 1854 ) 5 H.L.C. 185 can be distinguished , because there the promisor made it clear that she did not intend to be legally bound , whereas in
the cases to which I refer the proper inference was that the promisor did intend to be bound .
</item 2>

<item 3>
Central London Property Trust Ltd v High Trees House Ltd
for last two quarters of 1945 ) . Judgment ( edit ) Based on previous judgments as Hughes v Metropolitan Railway Co , Denning J held that the full rent was
payable from the time that the flats became fully occupied in mid-1945 . However , he continued in an obiter statement that if Central London had tried to claim
for the full rent from 1940 onwards , they would not have been able to . This was reasoned on the basis that if a party leads another party to believe that he
will not enforce his strict legal rights , then the Courts will prevent him from doing so at a later stage . Being obiter dicta and in a court of first instance
this was doubly not a binding precedent , yet it essentially created the doctrine of promissory estoppel .
</item 3>

<item 4>
Central London Property Trust Ltd v High Trees House Ltd
Central London Property Trust Ltd v. High Trees House Ltd - wikipedia Central London Property Trust Ltd v. High Trees House Ltd Jump to : navigation , search
High Trees case Court King 's Bench Division Decided 18 July 1946 Citation ( s ) ( 1947 ) KB 130 ; ( 1956 ) 1 All ER 256 ; 62 TLR 557 ; ( 1947 ) LJR 77 ; 175 LT
333 Court membership Judge ( s ) sitting Denning J Keywords Promissory estoppel Central London Property Trust Ltd v High Trees House Ltd ( 1947 ) KB 130 ( or
the High Trees case ) is an English contract law decision in the High Court . It reaffirmed and extended the doctrine of promissory estoppel in contract law in
England and Wales . However , the most significant part of the judgment is obiter dicta as it relates to hypothetical facts ; that is , the landlord did not
seek repayment of the full wartime rent .
</item 4>

<item 5>
Central London Property Trust Ltd v High Trees House Ltd
I am satisfied that a promise such as that to which I have referred is binding and the only question remaining for my consideration is the scope of the promise
in the present case . I am satisfied on all the evidence that the promise here was that the ground rent should be reduced to £ 1,250 a year as a temporary
expedient while the block of flats was not fully , or substantially fully let , owing to the conditions prevailing . That means that the reduction in the rent
applied throughout the years down to the end of 1944 , but early in 1945 it is plain that the flats were fully let , and , indeed the rents received from them (
many of them not being affected by the Rent Restrictions Acts ) , were increased beyond the figure at which it was originally contemplated that they would be
let . At all events the rent from them must have been very considerable . I find that the conditions prevailing at the time when the reduction in rent was made
, had completely passed away by the early months of 1945 .
</item 5>

<item 6>
Central London Property Trust Ltd v High Trees House Ltd
In my opinion , the time has now come for the validity of such a promise to be recognized . The logical consequence , no doubt is that a promise to accept a
smaller sum in discharge of a larger sum , if acted upon , is binding notwithstanding the absence of consideration : and if the fusion of law and equity leads
to this result , so much the better . That aspect was not considered in Foakes v. Beer ( 1884 ) 9 App . Cas. 605 . At this time of day however , when law and
equity have been joined together for over seventy years , principles must be reconsidered in the light of their combined effect . It is to be noticed that in
the Sixth Interim Report of the Law Revision Committee , pars. 35 , 40 , it is recommended that such a promise as that to which I have referred should be
enforceable in law even though no consideration for it has been given by the promisee . It seems to me that , to the extent I have mentioned , that result has
now been achieved by the decisions of the courts .
</item 6>

<item 7>
Central London Property Trust Ltd v High Trees House Ltd
In each case the court held the promise to be binding on the party making it , even though under the old common law it might be difficult to find any
consideration for it . The courts have not gone so far as to give a cause of action in damages for the breach of such a promise , but they have refused to allow
the party making it to act inconsistently with it . It is in that sense , and that sense only , that such a promise gives rise to an estoppel . The decisions
are a natural result of the fusion of law and equity : for the cases of Hughes v. Metropolitan Ry. Co. ( 1877 ) 2 App . Cas. 439 , 448 , Birmingham and District
Land Co. v. London & North Western Ry. Co. ( 1888 ) 40 Ch . D. 268 , 286 and Salisbury ( Marquess ) v. Gilmore ( 1942 ) 2 K.B. 38 , 51 , afford a sufficient
basis for saying that a party would not be allowed in equity to go back on such a promise .
</item 7>

<item 8>
United Kingdom corporation tax
Key cases which have been decided include : Hoechst -- where the Court found that the way the partial imputation system operated prior to its abolition in 1999
was discriminatory ; Lankhorst - Hohorst -- a German case which implied that the UK 's transfer pricing and thin capitalisation legislation may have been
contrary to EU legislation ( the 2004 Finance Act made changes to counter this threat ) ; Marks and Spencer -- where it was claimed that UK parents should be
able to relieve the losses of overseas subsidiaries against the tax profits of their UK subgroup ( On 7 April 2005 , the Advocate - General gave an opinion
supporting the claim of a UK parent to offset losses of its EU subsidiaries , where no effective loss relief was available in the EU Member States the
subsidiaries were resident in ) . However , in the final judgment , a compromise agreement was reached in which the national interest to prevent excessive loss
of tax was held to outweigh in most circumstances the restriction on the freedom of movement of capital .
</item 8>

<item 9>
Central London Property Trust Ltd v High Trees House Ltd
In Amalgamated Investment Co v Texas Bank it was decided that proprietory estoppel can act as a sword and not merely as a shield ( that is , it can be used as a
cause of action rather than merely providing a defence to an action ) . See also ( edit ) English contract law Estoppel Promise References ( edit ) Jump up ^
Collier v P & MJ Wright ( Holdings ) Ltd ( 2007 ) EWCA Civ 1329 Jump up ^ Amalgamated Investment Co v Texas Bank , ( 1982 ) EWHC 84 ( QB ) .
</item 9>

<item 10>
Central London Property Trust Ltd v High Trees House Ltd
Here it was binding as covering the period down to the early part of 1945 , and as from that time full rent is payable . I therefore give judgment for the
plaintiff company for the amount claimed . Significance ( edit ) Advances have been made in promissory estoppel since its inception in High Trees to create a
new inroad into the rule in Pinnel 's case that an agreement to accept part payment of a debt in full satisfaction of it is unenforceable for want of
consideration . Denning commented that such an agreement should now be enforceable under the doctrine of promissory estoppel , and indeed the plaintiff did not
seek the full debt on the basis of what was fair and , perhaps , thought was the law . However , the courts were at first reluctant to overrule or distinguish
cases like Pinnel 's case and Foakes v Beer having formed part of the common law for so long . Lady Justice Arden in Collier v P & MJ Wright ( Holdings ) Ltd (
2007 ) accepted in principle that High Trees could be used to extinguish a creditor 's right to full payment of a debt in such circumstances .
</item 10>

<item 11>
Central London Property Trust Ltd v High Trees House Ltd
Retrieved from `` https://en.wikipedia.org/w/index.php?title=Central_London_Property_Trust_Ltd_v_High_Trees_House_Ltd&oldid=837737647 '' Categories : English
contract case law Lord Denning cases English enforceability case law English estoppel case law 1946 in British law High Court of Justice cases 1946 in case law
Hidden categories : Use British English from August 2015 Use dmy dates from February 2012 Talk Contents About Wikipedia Add links This page was last edited on
22 April 2018 , at 18 : 40 . Text is available under the Creative Commons Attribution - ShareAlike License ; additional terms may apply . By using this site ,
you agree to the Terms of Use and Privacy Policy . Wikipedia ® is a registered trademark of the Wikimedia Foundation , Inc. , a non-profit organization . About
Wikipedia
</item 11>

<item 12>
New Earswick
The first 28 houses were built between 1902 and 1904 by the architect Raymond Unwin , after which the Joseph Rowntree Village Trust ( now the Joseph Rowntree
Housing Trust ) was established to continue building and manage the new village . The Joseph Rowntree Housing Trust is part of the Joseph Rowntree Foundation .
The village had contemporaries such as Bournville , Saltaire , Port Sunlight and others . This was in sharp contrast to the slums that had developed in York and
other cities during the previous century , the deprivation of which had been revealed in Seebohm Rowntree 's report of 1901 , entitled Poverty : a study of town
life . It revealed appalling statistics of dark , overcrowded and insanitary housing . As a result of the report , Joseph Rowntree 's conviction that it must be
possible to provide better housing for people on low incomes led him to acquire 150 acres of land near the village of Earswick , two and a half miles to the
north of the centre of York .
</item 12>

<item 13>
Central London Property Trust Ltd v High Trees House Ltd
It was a representation , in effect , as to the future , namely , that payment of the rent would not be enforced at the full rate but only at the reduced rate .
Such a representation would not give rise to an estoppel , because , as was said in Jorden v. Money ( 1854 ) 5 H.L.C. 185 , a representation as to the future
must be embodied as a contract or be nothing . But what is the position in view of developments in the law in recent years ? The law has not been standing still
since Jorden v. Money ( 1854 ) 5 H.L.C. 185 . There has been a series of decisions over the last fifty years which , although they are said to be cases of
estoppel are not really such . They are cases in which a promise was made which was intended to create legal relations and which , to the knowledge of the
person making the promise , was going to be acted on by the person to whom it was made and which was in fact so acted on . In such cases the courts have said
that the promise must be honoured .
</item 13>

<item 14>
New Earswick
The planner Raymond Unwin and the architect Barry Parker were commissioned to produce an overall plan for a new ' garden ' village and the detailed designs for
its first houses . They also designed the garden cities of Letchworth and Welwyn Garden City . The building of New Earswick created a balanced village community
where rents were kept low , but still represented a modest commercial return on the capital invested . Houses were open to any working people , not just
Rowntree employees . The village was to be a demonstration of good practice . The Trust Deed of the Joseph Rowntree Village Trust , which was set up in 1904 to
build and manage New Earswick , safeguarded generous open green space . All the grass verges were planted with trees after which almost all the roads are named
. The village was built with bricks that were made in the brickworks on the outskirts of New Earswick . From 1950 the brickyard , which closed down in the 1930s
, was developed into a nature reserve . Due to their religious beliefs , The Rowntree family decreed there would not be a public house in the village .
</item 14>

<item 15>
United Kingdom corporation tax
`` Key economic events 1955 -- 1979 '' . biz / ed . Retrieved 17 May 2007 . `` Rates of Coorporation Tax '' ( PDF ) . HMRC . March 2007 . Archived from the
original ( PDF ) on 9 June 2007 . Retrieved 17 May 2007 . `` Metallgesellschaft Ltd and Others , Hoechst AG , Hoechst UK Ltd and Commissioners of Inland Revenue
, H.M. Attorney General ECJ Cases C - 397 / 98 and 410 / 98 ( Joined cases ) '' . European Court of Justice . 8 March 2001 . Retrieved 17 May 2007 . ``
Lankhorst - Hohorst and Finanzamt Steinfurt EJC case C - 324 / 00 '' . European Court of Justice . 12 December 2002 . Retrieved 18 May 2007 . `` Marks and
Spencer plc v David Halsey ( Her Majesty 's Inspector of Taxes ) ( 2005 ) EUECJ C - 446 / 03 '' .
</item 15>

<item 16>
Central London Property Trust Ltd v High Trees House Ltd
If I were to consider this matter without regard to recent developments in the law , there is no doubt that had the plaintiffs claimed it , they would have been
entitled to recover ground rent at the rate of £ 2,500 a year from the beginning of the term , since the lease under which it was payable was a lease under seal
which , according to the old common law , could not be varied by an agreement by parol ( whether in writing or not ) , but only by deed . Equity , however
stepped in , and said that if there has been a variation of a deed by a simple contract ( which in the case of a lease required to be in writing would have to
be evidenced by writing ) , the courts may give effect to it as is shown in Berry v. Berry ( 1929 ) 2 K.B. 316 . That equitable doctrine , however , could
hardly apply in the present case because the variation here might be said to have been made without consideration . With regard to estoppel , the representation
made in relation to reducing the rent was not a representation of an existing fact .
</item 16>

<item 17>
Speed limit
`` ' Scrap speed cameras now ' '' . London : The Telegraph . Retrieved 2010 - 04 - 17 . Jump up ^ J.S. Dean . `` Murder most foul '' . Jump up ^ Criminal on the
road . Tavistock Publications . 1964 . p. 102 . ISBN 978 - 0 - 415 - 26416 - 7 . Retrieved 2010 - 04 - 27 . Moreover it has been the result of continued
compromise between two bitterly opposed factions : those who are against the motorist and will do all they can to constrain him , and those who oppose
constraints unless they are relatively minor in their effects . Examples of both sides are , respectively , the Pedestrians ' Association and the Automobile
Association . The survey shows also that motoring law in 1903 and 1930 wa framed by legislators who knew little of the motor vehicle . Jump up ^ `` Regulation
615 of the H.T.A '' . E-laws Government Website . Retrieved 28 March 2015 . Jump up ^ `` About limits - Speed limits '' . The official New Zealand Road Code .
</item 17>

<item 18>
Central London Property Trust Ltd v High Trees House Ltd
Denning J held estoppel to be applicable if ... ... a promise was made which was intended to create legal relations and which , to the knowledge of the person
making the promise , was going to be acted on by the person to whom it was made and which was in fact so acted on . Contents ( hide ) 1 Facts 2 Judgment 3
Significance 4 See also 5 References Facts ( edit ) In 1937 , High Trees House Ltd leased a block of flats in Clapham , London , for a rate £ 2500 / year from
Central London Property Trust Ltd . Due to the conditions during the beginning of World War II occupancy rates were drastically lower than normal . In January
1940 , to ameliorate the situation , the parties made an agreement in writing to reduce rent by half . However , neither party stipulated the period for which
this reduced rental was to apply . Over the next five years , High Trees paid the reduced rate while the flats began to fill , and by 1945 , the flats were back
at full occupancy . Central London sued for payment of the full rental costs from June 1945 onwards ( i.e.
</item 18>

<item 19>
Central London Property Trust Ltd v High Trees House Ltd
I am satisfied that the promise was understood by all parties only to apply under the conditions prevailing at the time when it was made , namely , when the
flats were only partially let , and that it did not extend any further than that . When the flats became fully let , early in 1945 , the reduction ceased to
apply . In those circumstances , under the law as I hold it , it seems to me that rent is payable at the full rate for the quarters ending September 29 and
December 25 , 1945 . If the case had been one of estoppel , it might be said that in any event the estoppel would cease when the conditions to which the
representation applied came to an end , or it also might be said that it would only come to an end on notice . In either case it is only a way of ascertaining
what is the scope of the representation . I prefer to apply the principle that a promise intended to be binding , intended to be acted on and in fact acted on ,
is binding so far as its terms properly apply .
</item 19>

<item 20>
The Stanley Hotel
He lived to the ripe age of 91 , dying of a heart attack in Newton , Massachusetts , one year after his wife , in 1940 . By 1907 , Stanley had recovered
completely . However , not content with the rustic accommodations , lazy pastimes and relaxed social scene of their new summer home , Stanley resolved to turn
Estes Park into a resort town . In 1907 , construction began on the Hotel Stanley , a 48 - room grand hotel that catered to the class of wealthy urbanites who
composed the Stanleys ' social circle back east . The 4th Earl of Dunraven and Mount - Earl The land was officially purchased in 1908 through the
representatives of Lord Dunraven , the Anglo - Irish peer who had originally acquired it by stretching the provisions of the Homestead Act and pre-emption
rights . Between 1872 and 1884 , Dunraven claimed 15,000 acres ( 61 km ) of the Estes Valley in an unsuccessful attempt to create a private hunting preserve ,
making him one of the largest foreign holders of American lands .
</item 20>
=== END ITEM id=424751e9c5519d9b ===

=== ITEM id=ec9f63e82f4e6e03 ===
Gold sentences and facts:
Sentence 0: Douglas Irving Pederson ( born January 31 , 1968 ) is an American football coach who is currently the head coach of the Philadelphia Eagles of the National Football League ( NFL ) . He served as the offensive coordinator of the Kansas City Chiefs from 2013 -- 2015 . He spent most of his playing career as a member of the Green Bay Packers , serving as a backup quarterback to Brett Favre and holder on placekicks , and winning Super Bowl XXXI with the team over the New England Patriots . He was also a backup to Dan Marino as a member of the Miami Dolphins , and a starting quarterback for the Eagles and Cleveland Browns .
  Fact 0.0: Douglas Irving Pederson was born on January 31, 1968.
  Fact 0.1: Douglas Irving Pederson is an American football coach.
  Fact 0.2: Douglas Irving Pederson is currently the head coach of the Philadelphia Eagles.
  Fact 0.3: The Philadelphia Eagles are a team of the National Football League (NFL).
  Fact 0.4: Douglas Irving Pederson served as the offensive coordinator of the Kansas City Chiefs from 2013 to 2015.
  Fact 0.5: Douglas Irving Pederson spent most of his playing career as a member of the Green Bay Packers.
  Fact 0.6: Douglas Irving Pederson served as a backup quarterback to Brett Favre with the Green Bay Packers.
  Fact 0.7: Douglas Irving Pederson served as holder on placekicks with the Green Bay Packers.
  Fact 0.8: Douglas Irving Pederson won Super Bowl XXXI with the Green Bay Packers over the New England Patriots.
  Fact 0.9: Douglas Irving Pederson was also a backup to Dan Marino as a member of the Miami Dolphins.
  Fact 0.10: Douglas Irving Pederson was a starting quarterback for the Philadelphia Eagles.
  Fact 0.11: Douglas Irving Pederson was a starting quarterback for the Cleveland Browns.

Retrieved items:
<item 1>
Doug Pederson
After spending the 1991 season as a free agent , the New York / New Jersey Knights of the World League of American Football ( WLAF ) drafted him in the fifth
round for the first pool of draft - eligible players on February 4 , 1992 . The second pool , which was drafted from on February 20 , consisted of players
allocated by NFL teams to the league . He was the backup quarterback to Reggie Slack with the Knights from March to May 1992 . After the WLAF season finished ,
he was re-signed by the Dolphins on June 2 , 1992 . Pederson spent 1992 training camp with the Dolphins , before being released during final roster cuts again .
He was subsequently re-signed to the team 's practice squad , where he practiced on the scout team until he was waived on October 8 , 1992 . He was re-signed by
the Dolphins after the season on March 3 , 1993 . After his third training camp with the Dolphins , he was waived again on August 31 , 1993 .
</item 1>

<item 2>
Doug Pederson
) Andy Reid ( 1999 -- 2012 ) Chip Kelly ( 2013 -- 2015 ) Pat Shurmur # ( 2015 ) Doug Pederson ( 2016 -- ) Pound ( # ) sign denotes interim head coach .
Retrieved from `` https://en.wikipedia.org/w/index.php?title=Doug_Pederson&oldid=832875504 '' Categories : 1968 births Living people American football
quarterbacks Cleveland Browns players Green Bay Packers players High school football coaches in the United States Kansas City Chiefs coaches Louisiana -- Monroe
Warhawks football players Miami Dolphins players New York / New Jersey Knights players People from Moorestown , New Jersey Philadelphia Eagles head coaches
Philadelphia Eagles players Players of American football from Washington ( state ) Rhein Fire players Sportspeople from Bellingham , Washington Super Bowl
champions Super Bowl - winning head coaches Hidden categories : Pages using citations with accessdate and no URL Pages containing links to subscription - only
content Philadelphia Eagles currentteam parameter articles NFL player with coaching information Infobox NFL biography articles missing alt text Talk Contents
About Wikipedia Italiano Português Suomi Edit links This page was last edited on 28 March 2018 , at 13 : 22 .
</item 2>

<item 3>
Doug Pederson
Pederson started as the third quarterback behind Couch and Spergon Wynn , until Couch suffered a season - ending injury in week 7 . Pederson started the next
six games , posting a 1 -- 5 record . In a week 13 game against the Baltimore Ravens , he was knocked out of the game with bruised ribs and replaced with Wynn .
Wynn started the next week against the Jacksonville Jaguars , but he suffered a season - ending injury and Pederson replaced him . Pederson returned for the
final two games of the season , losing both , including a 35 -- 24 loss to his former team , the Eagles , and a 24 -- 0 shutout loss to the Tennessee Titans .
Pederson was released after the season on February 22 , 2001 . Green Bay Packers ( second stint ) ( edit ) The Packers re-signed Pederson to a one - year
contract on March 13 , 2001 , to replace backup Matt Hasselbeck , who was traded to the Seattle Seahawks . Pederson was the primary backup to Favre for the
entire 2001 season , and was the primary placekick holder in every game .
</item 3>

<item 4>
Doug Pederson
The New York Times . December 9 , 2000 . Retrieved 2017 - 08 - 06 . Jump up ^ `` Quarterback Doug Pederson officially rejoins Packers , reports Monday ; Horacek
also added '' . packers.com . March 13 , 2001 . Retrieved 2017 - 08 - 06 . Jump up ^ `` Packers Re-Sign QB Doug Pederson '' . packers.com. April 29 , 2003 .
Retrieved 2017 - 08 - 06 . Jump up ^ `` Giants release Collins , focus search for backup on O'Donnell '' . Buffalo News . April 29 , 2004 . Retrieved 2017 - 08
- 06 . Jump up ^ `` Packers cut former No. 1 pick Tim Couch '' . ESPN.com . September 5 , 2004 . Retrieved 2017 - 08 - 06 . Jump up ^ Stapleton , Arnie (
October 4 , 2004 ) . `` Packers Suffer A Giant Loss '' . The Washington Post .
</item 4>

<item 5>
Doug Pederson
1965 ) Frank Ryan ( 1962 -- 1968 ) Gary Lane ( 1967 ) Bill Nelsen ( 1968 -- 1972 ) Mike Phipps ( 1970 -- 1976 ) Don Gault ( 1970 ) Brian Sipe ( 1974 -- 1983 )
Will Cureton ( 1975 ) Dave Mays ( 1977 ) Terry Luck ( 1977 ) Paul McDonald ( 1982 -- 1984 ) Gary Danielson ( 1985 -- 1988 ) Bernie Kosar ( 1985 -- 1993 ) Jeff
Christensen ( 1987 ) Mike Pagel ( 1988 , 1990 ) Don Strock ( 1988 ) Mike Tomczak ( 1992 ) Todd Philcox ( 1992 -- 1993 ) Vinny Testaverde ( 1993 -- 1995 ) Mark
Rypien ( 1994 ) Eric Zeier ( 1995 ) Ty Detmer ( 1999 ) Tim Couch ( 1999 -- 2003 ) Doug Pederson ( 2000 ) Spergon Wynn ( 2000 ) Kelly Holcomb ( 2002 --
</item 5>

<item 6>
Doug Pederson
Bustle Chris Scelfo Green Bay Packers Super Bowl XXXI champions 4 Brett Favre 7 Kyle Wachholtz 9 Jim McMahon 13 Chris Jacke 17 Craig Hentrich 18 Doug Pederson
21 Craig Newsome 25 Dorsey Levens 27 Calvin Jones 28 Roderick Mullen 30 William Henderson 32 Travis Jervey 33 Doug Evans 34 Edgar Bennett 36 LeRoy Butler 37
Tyrone Williams 39 Mike Prior 40 Chris Hayes 41 Eugene Robinson 46 Michael Robinson 51 Brian Williams 52 Frank Winters 53 George Koonce 54 Ron Cox 55 Bernardo
Harris 56 Lamont Hollinquest 59 Wayne Simmons 62 Marco Rivera 63 Adam Timmerman 64 Bruce Wilkerson 65 Lindsay Knapp 67 Jeff Dellenbach 68 Gary Brown 71 Santana
Dotson 72 Earl Dotson 73 Aaron Taylor 75 Ken Ruettgers 77 John Michels 80 Derrick Mayes 81 Desmond Howard ( MVP ) 82 Don Beebe 83 Jeff Thomason 84 Andre Rison
85 Terry Mickens 86 Antonio Freeman 87 Robert Brooks 88 Keith Jackson 89 Mark
</item 6>

<item 7>
Doug Pederson
In a week 3 game against the Indianapolis Colts , Pederson replaced Favre in a blowout loss and went 4 - of - 6 for 34 yards and an interception . The next week
, a week 4 game against the New York Giants , Favre sustained a concussion in the third quarter , and Pederson replaced him at quarterback . Pederson went 7 -
of - 17 for 86 yards and an interception in the loss before he suffered a hit to his side in the third quarter that resulted in a cracked bone in his back , a
torn muscle in his side , and a broken rib . He stayed in the game up until the last snap , when he was replaced by third - string quarterback Craig Nall .
Pederson was placed on injured reserve on October 7 , ending his season . He retired in March 2005 to become a head coach at Calvary Baptist Academy . Coaching
career ( edit ) High school ( edit ) After his retirement , Pederson was hired as head football coach of Calvary Baptist Academy , a private Christian high
school in Shreveport , Louisiana .
</item 7>

<item 8>
Doug Pederson
Doug Pederson - wikipedia Doug Pederson Jump to : navigation , search Not to be confused with Doug Peterson . Doug Pederson Pederson in 2016 Philadelphia Eagles
Position : Head coach Born : ( 1968 - 01 - 31 ) January 31 , 1968 ( age 50 ) Bellingham , Washington Height : 6 ft 3 in ( 1.91 m ) Weight : 221 lb ( 100 kg )
Career information High school : Ferndale ( WA ) College : Northeast Louisiana Undrafted : 1991 Career history As player : Miami Dolphins ( 1991 ) * New York /
New Jersey Knights ( 1992 ) Miami Dolphins ( 1992 -- 1994 ) Carolina Panthers ( 1995 ) * Rhein Fire ( 1995 ) Miami Dolphins ( 1995 ) Green Bay Packers ( 1995 --
1998 ) Philadelphia Eagles ( 1999 ) Cleveland Browns ( 2000 ) Green Bay Packers ( 2001 -- 2004 ) * Offseason and / or practice squad member only As coach :
Calvary Baptist Academy ( 2005 -- 2008 ) Head coach Philadelphia Eagles ( 2009 -- 2010 ) Offensive quality
</item 8>

<item 9>
Doug Pederson
Retrieved 2017 - 08 - 06 . Jump up ^ `` Eagles head coach Doug Pederson gives glory to God , says his faith keeps him grounded '' . Jump up ^ McLane , Jeff (
September 11 , 2016 ) . `` Pederson goes on without his first mentor -- his late father '' . The Philadelphia Inquirer . Retrieved 2017 - 08 - 06 . Jump up ^
Cuellar , Dann . `` Doug Pedersons ' neighbors ready to welcome him back home '' , WPVI - TV , January 19 , 2016 . Accessed November 29 , 2017 . `` New
Philadelphia Eagles head coach Doug Pederson and his family are excited about moving back to the area ... Before moving to Kansas City in 2011 , the Pederson
family lived on a cul - de-sac in the unit block of Hamilton Court in Moorestown , New Jersey . '' External links ( edit ) Philadelphia Eagles profile Current
head coaches of the National Football League American Football Conference AFC East AFC North AFC South AFC West Sean McDermott ( Buffalo Bills ) Adam Gase (
Miami Dolphins ) Bill Belichick ( New England Patriots ) Todd Bowles
</item 9>

<item 10>
Doug Pederson
Stan Humphries ( 1986 -- 1987 ) Doug Pederson ( 1987 -- 1990 ) Wendal Lowrey ( 1991 -- 1992 ) Robert Cobb ( 1993 ) Raymond Philyaw ( 1993 -- 1996 ) Daniel
Jeremiah ( 1997 ) Andre Vige ( 1998 ) Andy Chance ( 1999 -- 2001 ) Steven Jyles ( 2002 -- 2005 ) Kinsmon Lancaster ( 2006 -- 2008 ) Trey Revell ( 2007 -- 2009 )
Cody Wells ( 2009 , 2012 ) Kolton Browning ( 2010 -- 2013 ) Brayle Brown ( 2013 ) Pete Thomas ( 2014 ) Garrett Smith ( 2015 -- 2017 ) Earnest Carrington ( 2015
) Will Collins ( 2016 ) Caleb Evans ( 2016 -- 2017 ) 1987 Northeast Louisiana Indians football -- NCAA Division I - AA national champions Teddy Garcia Jackie
Harris Stan Humphries Doug Pederson Head coach : Pat Collins Assistant coaches : Rickey Bustle Chris Scelfo Green Bay Packers Super Bowl XXXI champions 4 Brett
Favre
</item 10>

<item 11>
Doug Pederson
-- 2008 ) Head coach Philadelphia Eagles ( 2009 -- 2010 ) Offensive quality control coordinator Philadelphia Eagles ( 2011 -- 2012 ) Quarterbacks coach Kansas
City Chiefs ( 2013 -- 2015 ) Offensive coordinator Philadelphia Eagles ( 2016 -- present ) Head coach Career highlights and awards As player Super Bowl champion
( XXXI ) As coach Super Bowl champion ( LII ) Career NFL statistics Pass attempts : 522 Pass completions : 286 Percentage : 54.7 TD -- INT : 12 -- 19 Passing
yards : 2,762 Passer rating : 62.3 Player stats at NFL.com Head coaching record Regular season : 20 -- 12 (. 625 ) Postseason : 3 -- 0 ( 1.000 ) Career : 23 --
12 (. 657 ) Coaching stats at PFR Douglas Irving Pederson ( born January 31 , 1968 ) is an American football coach who is currently the head coach of the
Philadelphia Eagles of the National Football League ( NFL ) . He served as the offensive coordinator of the Kansas City Chiefs from 2013 -- 2015 .
</item 11>

<item 12>
Doug Pederson
Pederson re-signed with the Dolphins again in June 1995 . After competing with Dan McGwire throughout training camp , Pederson was waived on August 22 , 1995 .
Marino suffered a knee injury during a week 6 game , so Pederson was re-signed on October 10 to serve as the third quarterback behind Kosar and McGwire for the
next two games . He was released again after Marino returned for week 9 on October 24 . First stint with Packers ( edit ) Pederson worked out for the Green Bay
Packers following week 10 in 1995 , due to a season - ending injury suffered by backup Ty Detmer and a minor injury sustained by starter Brett Favre . Third -
string quarterback T.J. Rubley was forced to play in week 10 and threw a game - ending interception after calling an audible , going against head coach Mike
Holmgren 's playcall . The Packers signed Bob Gagliano to serve as the third - stringer quarterback for weeks 11 and 12 . Pederson replaced Gagliano as the
third - string quarterback when he signed with the Packers on November 22 , 1995 .
</item 12>

<item 13>
Doug Pederson
In his final start as an Eagle , Pederson was benched at halftime of a week 9 game against the Carolina Panthers after going 3 - of - 9 for 28 yards and being
down 23 -- 0 . He did not see game action at quarterback again until a week 14 game against the Cowboys in which McNabb suffered an injury in the fourth quarter
. Pederson went 8 - for - 12 for 108 yards and a touchdown in the loss , and Koy Detmer received the start ahead of him in week 15 with McNabb still injured .
After spending the next season 's training camp with the team , the Eagles released Pederson on August 28 , 2000 . Cleveland Browns ( edit ) Pederson considered
retirement after being released by the Eagles , but instead signed a two - year contract with the Cleveland Browns on September 2 , 2000 . The Browns ' backup ,
Ty Detmer , suffered a season - ending injury , and the Browns needed a backup quarterback to starter Tim Couch . This was the second time in Pederson 's career
that he was signed to replace an injured Ty Detmer .
</item 13>

<item 14>
Doug Pederson
Jump up ^ Smith , Timothy W. ( May 17 , 1992 ) . `` Football ; Knights Do Their Part but Ca n't Gain Playoff Berth '' . The New York Times . Retrieved 2017 - 08
- 06 . Jump up ^ `` Transactions '' . The Dispatch . June 2 , 1992 . Retrieved 2017 - 08 - 06 . Jump up ^ `` Transactions '' . The New York Times . October 8 ,
1992 . Retrieved 2017 - 08 - 06 . Jump up ^ `` Sports Today '' . The Buffalo News . March 3 , 1993 . Retrieved 2017 - 08 - 06 . Jump up ^ `` Transactions '' .
The New York Times . August 31 , 1993 . Retrieved 2017 - 08 - 06 . Jump up ^ `` Transactions '' . The New York Times . September 1 , 1993 . Retrieved 2017 - 08
- 06 . Jump up ^ `` Doug Pederson '' . NFL.com .
</item 14>

<item 15>
Doug Pederson
NFL head coach ( edit ) On January 18 , 2016 , Pederson was hired as head coach of the Eagles replacing Chip Kelly . Despite having Sam Bradford on the roster
as the starting quarterback , the Eagles drafted Carson Wentz with the second overall pick in 2016 . Right before the 2016 season began , Bradford was traded to
the Minnesota Vikings and Wentz was named the starting quarterback as a rookie . Pederson and Wentz won their first three NFL games together , but finished the
season 7 -- 9 , missing the playoffs . Pederson 's second season was much more successful as he led the Eagles to a 13 - 3 record , winning them the NFC East
division championship and allotting them home - field advantage throughout the playoffs . Wentz , who was having a career year and was considered a front runner
for league MVP , tore his ACL in Week 14 , leaving backup Nick Foles with the starting job for the remainder of the year .
</item 15>

<item 16>
Doug Pederson
625 0 1.000 Coaching tree ( edit ) NFL head coaches under whom Pederson has served : Andy Reid , Philadelphia Eagles ( 2009 -- 2012 ) Kansas City Chiefs ( 2013
- 2015 ) Assistant coaches under Pederson who have become NFL head coaches : Frank Reich , Indianapolis Colts ( 2018 -- present ) Personal life ( edit )
Pederson was born to Teri ( née Boykin ) and Gordon `` Gordy '' Pederson ( 1939 -- 2016 ) on January 31 , 1968 , in Bellingham , Washington . A devout Christian
, Pederson and his wife Jeannie have three sons . Pederson has been a resident of Moorestown , New Jersey . References ( edit ) Jump up ^ Cahill , Dan ( January
25 , 2016 ) . `` Ron Rivera could become one of four to win Super Bowl as player and coach '' . chicago.suntimes.com . Retrieved February 19 , 2018 . Jump up ^
McCallister , Laura ( January 11 , 2013 ) . `` Andy Reid fills out coaching staff , including coordinators '' .
</item 16>

<item 17>
Doug Pederson
He spent most of his playing career as a member of the Green Bay Packers , serving as a backup quarterback to Brett Favre and holder on placekicks , and winning
Super Bowl XXXI with the team over the New England Patriots . He was also a backup to Dan Marino as a member of the Miami Dolphins , and a starting quarterback
for the Eagles and Cleveland Browns . In his second season as the Eagles ' head coach , Pederson won Super Bowl LII ( also against the Patriots ) , marking the
first Super Bowl title in franchise history . He also became just the fourth person , after Mike Ditka , Tom Flores , and Tony Dungy to win a Super Bowl as both
a player and head coach . Contents ( hide ) 1 Playing career 1.1 Early years 1.2 Professional 1.2. 1 Miami Dolphins 1.2. 2 First stint with Packers 1.2. 3
Philadelphia Eagles 1.2. 4 Cleveland Browns 1.2.
</item 17>

<item 18>
Doug Pederson
Pederson was able to steer the Dolphins to the win . Pederson also served as the backup to recently acquired Steve DeBerg for the three games Mitchell missed
with injury . He briefly entered a week 14 game against the New York Giants while DeBerg was receiving stitches on his face . Mitchell returned as the Dolphins
' starter after week 15 , and Pederson was released in favor of backup DeBerg and third - string quarterback Hugh Millen on December 16 , 1993 . Pederson
re-signed with the Dolphins on April 16 , 1994 , after the season ended . He spent the entire 1994 season on the Dolphins ' active roster as the third - string
quarterback behind Marino and Bernie Kosar . On February 15 , 1995 , Pederson was selected by the Carolina Panthers in the twenty - second round of the NFL
Expansion Draft , after being placed on the Dolphins ' available players list on January 19 , but was released on May 24 , 1995 . He returned to the World
League after his release , playing with Rhein Fire . Pederson re-signed with the Dolphins again in June 1995 .
</item 18>

<item 19>
Doug Pederson
3 Philadelphia Eagles 1.2. 4 Cleveland Browns 1.2. 5 Green Bay Packers ( second stint ) 2 Coaching career 2.1 High school 2.2 NFL assistant coaching positions
2.3 NFL head coach 2.4 Head coaching record 2.5 Coaching tree 3 Personal life 4 References 5 External links Playing career ( edit ) Early years ( edit )
Pederson was born in Bellingham , Washington , in 1968 . He attended Ferndale High School in nearby Ferndale , Washington , and was an All - State selection in
football , basketball , and baseball . After high school he graduated from Northeast Louisiana University , where he was quarterback from 1987 through 1990 . He
still holds multiple passing records at the school . Professional ( edit ) Miami Dolphins ( edit ) Pederson originally signed as a rookie free agent by the
Miami Dolphins on May 1 , 1991 , out of Northeast Louisiana University ( now University of Louisiana at Monroe ) in Monroe , Louisiana . He was waived on August
17 , 1991 , before the start of the regular season .
</item 19>

<item 20>
Doug Pederson
Calvary was going into its second year as a program when Pederson signed on in March 2005 . Pederson was the head coach at Calvary for four years , and held a
33 -- 7 record in the regular season and an 8 -- 3 record in the post-season . The Cavaliers were in the state playoffs all four years with Pederson as head
coach . In his first season in 2005 , the Cavaliers went 5 -- 6 and lost in the first round of the state playoffs . In 2007 , he led the Cavaliers to the
semi-finals and to their first district title . NFL assistant coaching positions ( edit ) On January 29 , 2009 , Pederson was hired as the offensive quality
control coach for the Philadelphia Eagles , reuniting him with his former head coach , Andy Reid . He was promoted to quarterbacks coach on February 8 , 2011 ,
replacing James Urban , who was promoted to assistant offensive coordinator . On January 11 , 2013 , Pederson followed Andy Reid to the Kansas City Chiefs to
serve as offensive coordinator .
</item 20>
=== END ITEM id=ec9f63e82f4e6e03 ===
