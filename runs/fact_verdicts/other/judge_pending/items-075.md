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

=== ITEM id=6916f0a5085b982e ===
Gold sentences and facts:
Sentence 0: Principal photography started April 26 , 1965 , at the 20th Century - Fox Studios and 20th Century - Fox Ranch , California . Other filming locations , simulating the desert , were Buttercup Valley , Arizona and Pilot Knob Mesa , California . The flying sequences were all filmed at Pilot Knob Mesa near Winterhaven , located in California 's Imperial Valley , on the western fringes of Yuma , Arizona .
  Fact 0.0: Principal photography started on April 26, 1965.
  Fact 0.1: Principal photography started at the 20th Century-Fox Studios in California.
  Fact 0.2: Principal photography started at the 20th Century-Fox Ranch in California.
  Fact 0.3: Other filming locations, which simulated the desert, were Buttercup Valley in Arizona.
  Fact 0.4: Other filming locations, which simulated the desert, were Pilot Knob Mesa in California.
  Fact 0.5: The flying sequences were all filmed at Pilot Knob Mesa.
  Fact 0.6: Pilot Knob Mesa is near Winterhaven.
  Fact 0.7: Pilot Knob Mesa is located in California's Imperial Valley.
  Fact 0.8: Pilot Knob Mesa is on the western fringes of Yuma, Arizona.

Retrieved items:
<item 1>
The Flight of the Phoenix (1965 film)
Dorfmann claims that the principles are exactly the same , and that in many aspects models require much more exacting designs and can be less forgiving than
full - size aircraft , but Towns and Moran are horrified at the idea of flying a plane made by a man who works with `` toys '' . Without any other choice ,
however , they decide to forge ahead with the plan . Just as the water supplies are exhausted , the Phoenix is completed . Only seven starter cartridges are
available for the engine , and the first four startup attempts are unsuccessful . Towns decides to fire the fifth cartridge with the ignition off , to clear the
engine 's cylinders , which he does over Dorfmann 's strenuous objection . The next startup is successful . The men pull the Phoenix to a nearby hilltop and
climb onto the wings . When Towns guns the engine , the Phoenix slides down the hill and along a lake bed before taking off . After landing at an oasis with a
manned oil rig , the men celebrate and Towns and Dorfmann are reconciled . Cast ( edit ) James Stewart as Capt .
</item 1>

<item 2>
The Flight of the Phoenix (1965 film)
Secaucus , New Jersey : Citadel Press , 1988 . ISBN 0 - 8065 - 1081 - 1 . External links ( edit ) The Flight of the Phoenix ( 1965 ) on IMDb The Flight of the
Phoenix at Rotten Tomatoes The Flight of the Phoenix at AllMovie The Jimmy Stewart Museum Home Page The Flight of the Phoenix at the TCM Movie Database The
Flight of the Phoenix at the American Film Institute Catalog ( hide ) Films directed by Robert Aldrich Big Leaguer ( 1953 ) World for Ransom ( 1954 ) Apache (
1954 ) Vera Cruz ( 1954 ) Kiss Me Deadly ( 1955 ) The Big Knife ( 1955 ) Autumn Leaves ( 1956 ) Attack ( 1956 ) Ten Seconds to Hell ( 1959 ) The Angry Hills (
1959 ) The Last Sunset ( 1961 ) Sodom and Gomorrah ( 1962 ) What Ever Happened to Baby Jane ? ( 1962 ) 4 for Texas ( 1963 ) Hush ... Hush ,
</item 2>

<item 3>
The Flight of the Phoenix (1965 film)
The R4Q - 1 was purchased from Allied Aircraft of Phoenix , Arizona . The aerial camera platform was a B - 25J Mitchell , N1042B , which was also used in the
1970 film Catch - 22 . The flying sequences were flown by Paul Mantz , co-owner of the Tallmantz Aviation , filling in for his partner Frank Tallman , who had
injured his leg . A famous racing / stunt / movie pilot and collector of warplanes , Paul Mantz was flying the Tallmantz Phoenix P - 1 , the machine that was ``
made of the wreckage '' , in front of the cameras on the morning of July 8 , 1965 . He was performing touch - and - go landings , and on one touchdown the
fuselage buckled . The movie model broke apart and cartwheeled , killing Mantz and seriously injuring stuntman Bobby Rose on board .
</item 3>

<item 4>
The Flight of the Phoenix (1965 film)
at 08 : 30 . Text is available under the Creative Commons Attribution - ShareAlike License ; additional terms may apply . By using this site , you agree to the
Terms of Use and Privacy Policy . Wikipedia ® is a registered trademark of the Wikimedia Foundation , Inc. , a non-profit organization . About Wikipedia
</item 4>

<item 5>
Robert Aldrich’s 1965 survival drama stars James Stewart, Richard Attenborough, Hardy Krüger, Peter Finch and Ernest Borgnine. After a sandstorm forces a cargo
plane down in the Sahara, dwindling-water survivors attempt to build a flyable aircraft from its wreckage, despite clashes and doubts about engineer Heinrich
Dorfmann’s expertise. The film was based on Elleston Trevor’s novel. Stunt pilot Paul Mantz died during filming of the Phoenix aircraft. Initially a box
</item 5>

<item 6>
The Flight of the Phoenix (1965 film)
Jump up ^ Variety staff ( 1964 ) . Flight of the Phoenix , film review , Variety , December 31 , 1964 . Retrieved 2018 - 01 - 19 . Jump up ^ The Academy of
Motion Picture Arts and Sciences . `` The 38th Academy Awards , 1966 '' , honoring the films of 1965 ; awards presented at Santa Monica Civic Auditorium , Santa
Monica , California , April 18 , 1966 . Retrieved 2018 - 01 - 19 . Further reading ( edit ) Cox , Stephen . It 's a Wonderful Life : A Memory Book . Nashville ,
Tennessee : Cumberland House , 2003 . ISBN 1 - 58182 - 337 - 1 . Eliot , Mark . Jimmy Stewart : A Biography . New York : Random House , 2006 . ISBN 1 - 4000 -
5221 - 1 . Hardwick , Jack and Ed Schnepf . `` A Viewer 's Guide to Aviation Movies . '' The Making of the Great Aviation Films .
</item 6>

<item 7>
The Flight of the Phoenix (1965 film)
The Making of the Great Aviation Films . General Aviation Series , Volume 2 , 1989 . Jones , Ken D. , Arthur F. McClure and Alfred E. Twomey . The Films of
James Stewart . New York : Castle Books , 1970 . Munn , Michael . Jimmy Stewart : The Truth Behind The Legend . Fort Lee , New Jersey : Barricade Books Inc. ,
2006 . ISBN 1 - 56980 - 310 - 2 . Pickard , Roy . Jimmy Stewart : A Life in Film . New York : St. Martin 's Press , 1992 . ISBN 0 - 312 - 08828 - 0 . Robbins ,
Jhan . Everybody 's Man : A Biography of Jimmy Stewart . New York : G.P. Putnam 's Sons , 1985 . ISBN 0 - 399 - 12973 - 1 . Thomas , Tony . A Wonderful Life :
The Films and Career of James Stewart . Secaucus , New Jersey : Citadel Press , 1988 .
</item 7>

<item 8>
The Flight of the Phoenix (1965 film)
Cast ( edit ) James Stewart as Capt . Frank Towns Richard Attenborough as Lew Moran Hardy Krüger as Heinrich Dorfmann Peter Finch as Capt . Harris Ernest
Borgnine as Trucker Cobb Ian Bannen as `` Ratbags '' Crow Ronald Fraser as Sgt . Watson Christian Marquand as Dr. Renaud Dan Duryea as Standish George Kennedy
as Mike Bellamy Gabriele Tinti as Gabriel Alex Montoya as Carlos Peter Bravos as Tasso William Aldrich as Bill Barrie Chase as Farida Stanley Ralph Ross as Arab
singer ( voice ; uncredited ) Production ( edit ) This section needs additional citations for verification . Please help improve this article by adding
citations to reliable sources . Unsourced material may be challenged and removed . ( January 2017 ) ( Learn how and when to remove this template message )
Locations ( edit ) Principal photography started April 26 , 1965 , at the 20th Century - Fox Studios and 20th Century - Fox Ranch , California . Other filming
locations , simulating the desert , were Buttercup Valley , Arizona and Pilot Knob Mesa , California .
</item 8>

<item 9>
The Flight of the Phoenix (1965 film)
Bosley Crowther of the New York Times dismissed it as `` grim and implausible '' , while Variety praised the film as an `` often - fascinating and superlative
piece of filmmaking highlighted by standout performances and touches that show producer - director at his best . '' Awards ( edit ) The Flight of the Phoenix
was nominated for two Academy Awards : Ian Bannen for Supporting Actor and Michael Luciano for Film Editing . See also ( edit ) Flight of the Phoenix ( 2004
film ) , a re-make of this film Lady Be Good ( aircraft ) List of American films of 1965 List of film accidents Survival film , about the film genre , with a
list of related films Tragedy at Kufra References ( edit ) ^ Jump up to : Solomon , Aubrey ( 2002 ) . Twentieth Century Fox : A Corporate and Financial History
( 1st ed . ) . Lanham , Maryland : Scarecrow . ISBN 9780810842441 . Jump up ^ Silver , Alain ; Ursini , James ( 1995 ) . Whatever Happened to Robert Aldrich ?
</item 9>

<item 10>
The Flight of the Phoenix (1965 film)
The flying sequences were all filmed at Pilot Knob Mesa near Winterhaven , located in California 's Imperial Valley , on the western fringes of Yuma , Arizona .
Aircraft used ( edit ) The Phoenix `` static '' model as seen in the film In 2005 , Hollywood aviation historian Simon Beck identified the aircraft used in the
film : Fairchild C - 82A Packet , N6887C -- flying shots . Fairchild C - 82A Packet , N4833V -- outdoor location wreck . Fairchild C - 82A Packet , N53228 --
indoor studio wreck . Fairchild R4Q - 1 Flying Boxcar ( the USMC C - 119C variant ) , BuNo. 126580 -- non-flying Phoenix prop . Tallmantz Phoenix P - 1 , N93082
-- flying Phoenix aircraft . North American O - 47 A , N4725V -- second flying Phoenix . The C - 82As were from Steward - Davies Inc. at Long Beach , California
, while the O - 47A came from the Planes of Fame air museum in California .
</item 10>

<item 11>
The Flight of the Phoenix (1965 film)
Whatever Happened to Robert Aldrich ? : His Life and Films ( 1st ed . ) . New York : Limelight Ed . p. 267 . ISBN 9780879101855 . Jump up ^ `` Box office Robert
ALDRICH '' . Box Office Story . 2013 - 05 - 27 . Retrieved 2017 - 01 - 18 . Jump up ^ `` The Flight of the Phoenix '' . Turner Classic Movies . Retrieved
February 29 , 2016 . Jump up ^ `` Final Flight - ' Phoenix ' '' . Check-six.com . Retrieved 2017 - 01 - 18 . Jump up ^ Crowther , Bosley ( 1966 - 02 - 01 ) . ``
Movie Review -- Screen : From the Ashes : ' Flight of the Phoenix ' on View at 2 Theaters '' . The New York Times ( nytimes.com ) . Retrieved 2018 - 01 - 19 .
Jump up ^ Variety staff ( 1964 ) .
</item 11>

<item 12>
The Flight of the Phoenix (1965 film)
.. Hush , Sweet Charlotte ( 1964 ) The Flight of the Phoenix ( 1965 ) The Dirty Dozen ( 1967 ) The Legend of Lylah Clare ( 1968 ) The Killing of Sister George (
1968 ) Too Late the Hero ( 1970 ) The Grissom Gang ( 1971 ) Ulzana 's Raid ( 1972 ) Emperor of the North Pole ( 1973 ) The Longest Yard ( 1974 ) Hustle ( 1975 )
Twilight 's Last Gleaming ( 1977 ) The Choirboys ( 1977 ) The Frisco Kid ( 1979 ) ... All the Marbles ( 1981 ) Retrieved from ``
https://en.wikipedia.org/w/index.
</item 12>

<item 13>
The Flight of the Phoenix (1965 film)
Although principal photography was completed on August 13 , 1965 , in order to complete filming , a North American O - 47 A ( N4725V ) from the Planes of Fame
Air Museum in Chino , California was modified and used as a flying Phoenix stand - in . With the canopy removed , a set of skids attached to the main landing
gear as well as ventral fin added to the tail , it sufficed as more - or-less a visual lookalike . Filming using the O - 47A was completed in October / November
1965 . It appears in the last flying scenes , painted to look like the earlier Phoenix P - 1 . The final production utilized a mix of footage that included the
O - 47A , the `` cobbled - together '' Phoenix and Phoenix P - 1 . The final credit on the screen was , `` It should be remembered ... that Paul Mantz , a fine
man and a brilliant flyer gave his life in the making of this film ... '' Reception ( edit ) The film opened in selected theaters on December 15 , 1965 , with a
full release in 1966 .
</item 13>

<item 14>
The Flight of the Phoenix (1965 film)
Moran struggles to keep the peace . Although Towns is resistant , Renaud points out that activity and any hope will keep the men 's morale up , and so Towns
agrees with the plan . Dorfmann supervises the reconstruction , while Towns remains doubtful . During the work , Gabriel commits suicide by slitting his wrist ,
making the men so depressed that they contemplate giving up the new plane 's construction . Dorfmann is caught exceeding his water ration , but explains that he
alone has been working continuously , and promises to not do it again while demanding they all work equally hard . Moran talks Towns into resuming work on the
aircraft . When the new aircraft is almost complete , Standish labels it `` The Phoenix '' after the mythical bird that is reborn from its ashes . Any good mood
, however , is quashed after a band of natives comes nearby . While the others ( and the aircraft ) remain hidden , Harris and Renaud go to ask them for help --
and are murdered . Additionally , Towns and Moran learn that Dorfmann designs model airplanes rather than full - sized ones .
</item 14>

<item 15>
The Flight of the Phoenix (1965 film)
org/w/index.php?title=The_Flight_of_the_Phoenix_(1965_film)&oldid=832173551 '' Categories : English - language films 20th Century Fox films 1965 films 1960s
disaster films 1960s drama films American adventure drama films American aviation films American disaster films American films Films scored by Frank De Vol
Films about aviation accidents or incidents Films based on British novels Films directed by Robert Aldrich Films set in deserts Films set in Libya Films set on
airplanes Films shot in Arizona Films shot in California American survival films Hidden categories : Wikipedia spam cleanup from January 2017 Wikipedia further
reading cleanup Pages using div col with deprecated parameters Articles needing additional references from January 2017 All articles needing additional
references Talk Contents About Wikipedia Català Deutsch Español Euskara Français Italiano Lëtzebuergesch Bahasa Melayu Nederlands 日本 語 Norsk Plattdüütsch Polski
Português Русский Srpskohrvatski / српскохрватски Svenska 8 more Edit links This page was last edited on 24 March 2018 ,
</item 15>

<item 16>
The Flight of the Phoenix (1965 film)
Watson ( Ronald Fraser ) of the British Army ; Dr. Renaud ( Christian Marquand ) , a physician ; Heinrich Dorfmann ( Hardy Krüger ) , a German aeronautical
engineer ; and an oil company accountant named Standish ( Dan Duryea ) . There are also several oil workers , including Trucker Cobb ( Ernest Borgnine ) , a
mentally - disturbed foreman ; Ratbags Crow ( Ian Bannen ) , a mean - spirited , sardonic Scot ; Carlos ( Alex Montoya ) and his pet monkey ; and Gabriel (
Gabriele Tinti ) . A sudden sandstorm disables the engines , forcing Towns to crash - land in the desert . As the aircraft careens to a stop , several oil drums
and oil drilling tools break loose and severely injure Gabriel 's leg . Two other workers are killed . The radio is unusable , but the survivors are too far off
- course to be found and rescued . They have a large quantity of dates for food , but their water will last for only ten to fifteen days even if they avoid
physical exertion .
</item 16>

<item 17>
The Flight of the Phoenix (1965 film)
Harris and Carlos attempt to walk to an oasis . Carlos leaves his monkey behind with the men . Harris and Towns refuse to let Cobb go along , but Cobb defiantly
follows and dies . Days later , Harris returns to the crash site alone and barely alive . Meanwhile , Dorfmann has been working on a radical idea : He believes
they can build a new aircraft from the wreckage . The C - 82 has twin booms extending rearwards from each engine and connected by the horizontal stabilizer .
Dorfmann 's plan is to attach the outer sections of the both wings to the left engine and left boom , discarding the center fuselage and both inner wing
sections of the aircraft . The passengers will ride on top of the wings . Harris and Moran believe he is either joking or delusional . The argument is
complicated by a personality clash between Towns , a proud old traditionalist aviator , and Dorfmann , an equally proud young technician . Moran struggles to
keep the peace .
</item 17>

<item 18>
The Flight of the Phoenix (1965 film)
The story describes a small group of men struggling to survive their aircraft 's emergency landing in the Sahara Desert , and stars Richard Attenborough , Peter
Finch , Hardy Krüger and Ernest Borgnine . The ensemble cast includes Ian Bannen , Ronald Fraser , Christian Marquand , Dan Duryea and George Kennedy as other
passengers on the aircraft . Though the film was a failure at the box office , it has since gained a large following . Contents ( hide ) 1 Plot 2 Cast 3
Production 3.1 Locations 3.2 Aircraft used 4 Reception 5 Awards 6 See also 7 References 8 Further reading 9 External links Plot ( edit ) Frank Towns ( James
Stewart ) is the pilot of a twin - engine Fairchild C - 82 Packet cargo plane flying from Jaghbub to Benghazi in Libya ; Lew Moran ( Richard Attenborough ) is
the navigator . The passengers include Capt . Harris ( Peter Finch ) and Sgt . Watson ( Ronald Fraser ) of the British Army ; Dr.
</item 18>

<item 19>
The Flight of the Phoenix (1965 film)
( January 2017 ) ( Learn how and when to remove this template message ) The Flight of the Phoenix 1965 theatrical release poster Directed by Robert Aldrich
Produced by Robert Aldrich Written by Lukas Heller Based on The Flight of the Phoenix by Elleston Trevor Starring James Stewart Richard Attenborough Hardy
Krüger Peter Finch Ernest Borgnine Ian Bannen Music by Frank De Vol Cinematography Joseph Biroc Edited by Michael Luciano Production company The Associates and
Aldrich Distributed by 20th Century Fox Release date December 15 , 1965 ( 1965 - 12 - 15 ) Running time 142 minutes Country United States Language English
Budget $5,355,000 or $3.8 million Box office $3 million ( US / Canada rentals ) 311,136 admissions ( France ) The Flight of the Phoenix is a 1965 American drama
film starring James Stewart , produced and directed by Robert Aldrich , and based on the 1964 novel The Flight of the Phoenix by Elleston Trevor .
</item 19>

<item 20>
The Flight of the Phoenix (1965 film)
The Flight of the Phoenix ( 1965 film ) - wikipedia The Flight of the Phoenix ( 1965 film ) Jump to : navigation , search This article 's further reading may
not follow Wikipedia 's content policies or guidelines . Please improve this article by removing less relevant or redundant publications with the same point of
view ; or by incorporating the relevant publications into the body of the article through appropriate citations .
</item 20>
=== END ITEM id=6916f0a5085b982e ===

=== ITEM id=08bd4a4bc1f884be ===
Gold sentences and facts:
Sentence 0: Draft lotteries were conducted again in 1970 ( for those born in 1951 ) and from 1971 to 1975 ( for 1952 to 1956 births ) . The draft numbers issued in 1972 were never used the next year to call for induction into service , because the last call was December 7 and authority to induct expired on June 30 , 1973 .
  Fact 0.0: Draft lotteries were conducted again in 1970 for men born in 1951.
  Fact 0.1: Draft lotteries were conducted from 1971 to 1975 for men born from 1952 to 1956.
  Fact 0.2: The draft numbers issued in 1972 were never used the next year to call men for induction into service.
  Fact 0.3: The last call for induction was on December 7.
  Fact 0.4: Authority to induct expired on June 30, 1973.
Sentence 1: On December 1 , 1969 , the Selective Service System of the United States conducted two lotteries to determine the order of call to military service in the Vietnam War for men born from 1944 to 1950 . These lotteries occurred during a period of conscription from just before World War II to 1973 . It was the first time a lottery system had been used to select men for military service since 1942 .
  Fact 1.0: On December 1, 1969, the Selective Service System of the United States conducted two lotteries.
  Fact 1.1: The 1969 lotteries determined the order of call to military service in the Vietnam War.
  Fact 1.2: The 1969 lotteries were for men born from 1944 to 1950.
  Fact 1.3: The 1969 lotteries occurred during a period of conscription from just before World War II to 1973.
  Fact 1.4: The 1969 lotteries were the first time a lottery system had been used to select men for military service since 1942.

Retrieved items:
<item 1>
Gerald Ford
President Thieu resigned on April 21 , 1975 , publicly blaming the lack of support from the United States for the fall of his country . Two days later , on
April 23 , Ford gave a speech at Tulane University . In that speech , he announced that the Vietnam War was over `` ... as far as America is concerned '' . The
announcement was met with thunderous applause . South Vietnamese refugees arrive on a U.S. Navy vessel during Operation Frequent Wind 1,373 U.S. citizens and
5,595 Vietnamese and third country nationals were evacuated from the South Vietnamese capital of Saigon during Operation Frequent Wind . In that operation ,
military and Air America helicopters took evacuees to U.S. Navy ships off - shore during an approximately 24 - hour period on April 29 to 30 , 1975 ,
immediately preceding the fall of Saigon . During the operation , so many South Vietnamese helicopters landed on the vessels taking the evacuees that some were
pushed overboard to make room for more people .
</item 1>

<item 2>
Draft lottery (1969)
Last modified 2009 - 03 - 24 . Confirmed 2011 - 05 - 26 . -- contemporary news stories , images of Official Orders ( call to physical exam , call to report ) ,
lottery results , Draft Board classifications , Vietnam troop levels , induction statistics 1917 -- 73 . David Lane ( 2003 ) . Introduction to Graphs : Clearing
Up the Draft with Graphs . Connexions. 18 July 2003 . Confirmed 2011 - 05 - 26 . -- list of draft ranks , additional analysis . Selective Service System ( 2009
) . The Vietnam Lotteries . SSS : History and Records . Last updated 2015 - 09 - 19 . Norton Starr ( 1997 ) . `` Nonrandom Risk : The 1970 Draft Lottery '' .
Journal of Statistics Education 5.2 ( 1997 ) . Confirmed 2011 - 05 - 26 . -- The online edition includes instructions for getting the data online and a lesson
plan for statistics class using the 1970 and 1971 draft lottery data .
</item 2>

<item 3>
Draft lottery (1969)
Jump up ^ 91st U.S. Congress . `` AN ACT To amend the Military Selective Service Act of 1967 ... '' ( pdf ) . United States Government Printing Office . ( Pub.
L. 91 -- 124 , 83 Stat. 220 , enacted November 26 , 1969 ) Jump up ^ Peters , Gerhard ; Woolley , John T. `` Richard Nixon : `` Executive Order 11497 - Amending
the Selective Service Regulations to Prescribe Random Selection , '' November 26 , 1969 `` . The American Presidency Project . University of California - Santa
Barbara . ^ Jump up to : `` Vietnam War Protests - Vietnam War - HISTORY.com '' . HISTORY.com . Retrieved 2017 - 12 - 05 . Jump up ^
https://www.nytimes.com/1984/09/02/us/college-enrollment-linked-to-vietnam-war.html , https://timesmachine.nytimes.com/timesmachine/1967/03/19/107186611.pdf
Jump up ^ Fisher , Anthony C. ( 1969 ) .
</item 3>

<item 4>
Draft lottery (1969)
Others left the country , commonly moving to Canada . The number of American citizens who moved to Canada during the Vietnam war because of the draft is
estimated to be around 125,000 ; it is believed that about half returned to the United States after the Nixon era ( when the war was also over ) ( 1975 ) .
Modification ( edit ) Lottery procedure was improved the next year although public discontent continued to grow until `` authority to induct expired on June 30
, 1973 '' . In 1970 , covering 1951 birthdates for use during 1971 ( sometimes called the 1971 draft ) , scientists at the National Bureau of Standards prepared
78 random permutations of the numbers 1 to 366 using random numbers selected from published tables . From the 78 permutations , 25 were selected at random and
transcribed to calendars using 1 = January 1 , 2 = January 2 , ... 365 = December 31 . Those calendars were sealed in envelopes. 25 more permutations were
selected and sealed in 25 more envelopes without transcription to calendars . The two sets of 25 envelopes were furnished to the Selective Service System .
</item 4>

<item 5>
Draft lottery (1969)
New York Times . p. 66 . Retrieved from `` https://en.wikipedia.org/w/index.php?title=Draft_lottery_(1969)&oldid=836891138 '' Categories : Vietnam War
Conscription in the United States 1969 in military history 1969 in the United States 1969 establishments in the United States 1973 disestablishments in the
United States Lotteries Hidden categories : Articles lacking in - text citations from October 2017 All articles lacking in - text citations All pages needing
factual verification Wikipedia articles needing factual verification from March 2010 All articles with unsourced statements Articles with unsourced statements
from December 2009 Talk Contents About Wikipedia Add links This page was last edited on 17 April 2018 , at 13 : 36 . About Wikipedia
</item 5>

<item 6>
Gerald Ford
forces . The accords had been negotiated by United States National Security Advisor Kissinger and North Vietnamese politburo member Lê Đức Thọ . South
Vietnamese President Nguyen Van Thieu was not involved in the final negotiations , and publicly criticized the proposed agreement . However , anti-war pressures
within the United States forced Nixon and Kissinger to pressure Thieu to sign the agreement and enable the withdrawal of American forces . In multiple letters
to the South Vietnamese president , Nixon had promised that the United States would defend Thieu 's government , should the North Vietnamese violate the accords
. In December 1974 , months after Ford took office , North Vietnamese forces invaded the province of Phuoc Long . General Trần Văn Trà sought to gauge any South
Vietnamese or American response to the invasion , as well as to solve logistical issues , before proceeding with the invasion . As North Vietnamese forces
advanced , Ford requested Congress approve a $722 million aid package for South Vietnam , funds that had been promised by the Nixon administration . Congress
voted against the proposal by a wide margin . Senator Jacob K. Javits offered `` ... large sums for evacuation , but not one nickel for military aid '' .
</item 6>

<item 7>
Draft lottery (1969)
Present day use ( edit ) The military draft method used back in the 1950s and 1960s involved using dates and numbers mixed randomly and then drawn to decide who
would go to war . In the present - day , not much has changed on how the draft would be conducted if it was ever needed . The Selective Service Committee who
presides over the draft procedures still have a large tumbler that holds all the number and dates that will be drawn to select candidates and the only thing
that seems to have changed between the method of the past and the present one is that instead of using pieces of paper in blue capsules the SSC now uses ping
pong balls with the dates and numbers on them . References ( edit ) Jump up ^ Selective Service System . `` 1970 Draft Lottery Results drawn December 1 , 1969
sorted by date '' . Archived from the original on 15 September 2012 . Retrieved 26 May 2012 . See also sorted by numeric order . ^ Jump up to : Norton Starr (
1997 ) . `` Nonrandom Risk : The 1970 Draft Lottery '' .
</item 7>

<item 8>
On December 1, 1969, the U.S. held its first draft lottery since 1942, assigning birthdates of men born 1944–1950 numbers determining 1970 induction and
examination order. September 14 drew number one; a second lottery ranked initials to break ties. Poorly mixed capsules produced a nonrandom pattern,
disproportionately assigning November–December birthdays low numbers and prompting criticism. Later lotteries used improved randomization. The draft fueled
antiwar resistance, evasion
</item 8>

<item 9>
Draft lottery (1969)
The North and the South began armed conflict against one another until the battle of Dien Bien Phu in 1954 ended with the Viet Minh forces as the victor .
Afterwards at the Geneva conference Vietnam was split along the 17th latitude . There was supposed to be a reunification election in 1956 but another leader
took over the South . Ngo Dinh Diem took over leadership from Emperor Bao Dai who took a very hard stance against communism . In other parts of the world , the
Cold War was intensifying between Soviet Russia and the United States . The U.S. was becoming more rigid in its policies with the communist allies of Russia .
President Dwight D. Eisenhower started supporting the South Vietnamese who were also against the communist north . The U.S. begun training and equipping Diem 's
forces with weapons . Conflicts between communist sympathizers began occurring in the South . At the time , the U.S. had only committed around 800 personnel to
train and outfit the South Vietnamese .
</item 9>

<item 10>
Draft lottery (1969)
In 1967 , the number of U.S. military personnel in Vietnam was around 500,000 . The war was costing the U.S. $25 billion a year , and many of the young men
drafted were being sent to a war they wanted no part of . Martin Luther King Jr. also started to support the anti-war movement on the grounds of it being
immoral and the amount of African Americans that were being killed . November 15 , 1969 marked the largest anti war movement in the history of the United States
. This protest featured many anti-war political speakers and popular singers of the time . Many people at the time saw Richard Nixon as a liar ; when he took
office , he claimed that he would begin troop withdrawals from Vietnam immediately . After ten months of being in office , the president had yet to start
withdrawals , anyone and the people felt lied to . Later , president Nixon claimed to have been watching sports as the anti-war demonstration took place outside
the White House . The 1970s were a time of turmoil in the United States , beginning with the civil rights movement which set the standards for practices by the
anti-war movement .
</item 10>

<item 11>
Draft lottery (1969)
The 1969 draft lottery only encouraged resentment of the Vietnam War and the draft . It strengthened the anti-war movement , and all over the United States ,
people decried discrimination by the draft system `` against low - education , low - income , underprivileged members of society '' . The draft lottery had
social and economic consequences because it generated resistance to military service and the resisters , draft evaders or `` draft dodgers '' , were generally
young , well - educated , healthy men . The fear of military service in Vietnam influenced many young men born in the late 1940s to join the National Guard .
These young men were aware that the National Guard would be unlikely to send its soldiers to Vietnam . Many men were unable to join the National Guard , even
though they had passed their physicals , because many state National Guards had long waiting lists just to enlist . Still others chose legal sanctions such as
imprisonment , either showing their disapproval by burning their draft cards or draft letters , or simply not presenting themselves for the military service
test . Others left the country , commonly moving to Canada .
</item 11>

<item 12>
Draft lottery (1969)
The draft numbers issued in 1972 were never used the next year to call for induction into service , because the last call was December 7 and authority to induct
expired on June 30 , 1973 . The 1972 to 1975 lottery numbers were used to call some men born 1953 to 1956 for physical exams . The highest number called for a
physical was 215 ( for tables 1970 through 1976 ) . Origins and consequences ( edit ) The reason for the 1969 draft was to add personnel to a war to stop the
spread of communism in Vietnam . After World War II , Japan left Vietnamese Emperor Bao Dai in command . Ho Chi Minh , another Vietnamese leader , saw this as
an opportunity to strike and took over Hanoi . Ho Chi Minh then set up the Democratic Republic of Vietnam . Emperor Bo , in the South , set up the Vietnam State
with Saigon as the capital . Ho Chi Minh was basing his political structure off of the communist states such as Russia while Emperor Bao Dai in the south wanted
a Vietnam that was modeled after the west , like the United States .
</item 12>

<item 13>
Draft lottery (1969)
had only committed around 800 personnel to train and outfit the South Vietnamese . In 1961 , the John F. Kennedy administration started working under the ``
Domino Theory , '' which stated that if South Vietnam was to fall to the North , then other places in southeast Asia were to become vulnerable to the communists
as well . This caused President Kennedy to begin sending additional American soldiers to Vietnam . By 1962 , there were around 9,000 personnel in Vietnam . In
1963 , a coup was organized by South Vietnamese generals which resulted in the death of Diem . President Lyndon B. Johnson increased U.S. personnel in Vietnam
due to the political instability in the country . In August 1964 , two U.S. warships were attacked by North Vietnamese torpedo boats . Johnson issued an attack
order against North Vietnam , and Congress passed a motion which gave him more authority over military decisions . In 1965 , President Johnson had sent 82,000
troops to Vietnam , and his officials wanted another 175,000 .
</item 13>

<item 14>
Draft lottery (1969)
Draft lottery ( 1969 ) - wikipedia Draft lottery ( 1969 ) Jump to : navigation , search This article includes a list of references , but its sources remain
unclear because it has insufficient inline citations . Please help to improve this article by introducing more precise citations . ( October 2017 ) ( Learn how
and when to remove this template message ) Representative Alexander Pirnie ( R - NY ) drawing the first number . On December 1 , 1969 , the Selective Service
System of the United States conducted two lotteries to determine the order of call to military service in the Vietnam War for men born from 1944 to 1950 . These
lotteries occurred during a period of conscription from just before World War II to 1973 . It was the first time a lottery system had been used to select men
for military service since 1942 . The lottery numbers assigned in December 1969 were used during calendar year 1970 both to call for induction and to call for
physical examination , a preliminary call covering more men .
</item 14>

<item 15>
The 1973 accords, negotiated by Kissinger and Lê Đức Thọ without South Vietnamese President Nguyễn Văn Thiệu’s participation, enabled U.S. withdrawal after
Nixon pressured Thiệu to sign and promised continued defense. In December 1974, North Vietnam invaded Phước Long. Ford sought $722 million in aid, but Congress
rejected it. Thiệu resigned April 21, 1975, blaming U.S. abandonment. Two days later,
</item 15>

<item 16>
Gerald Ford
Pardon given by President Ford under Proclamation 4313 Draft dodgers and Deserters ( edit ) On September 16 , shortly after he announced the Nixon pardon , Ford
introduced a conditional amnesty program for Vietnam War draft dodgers who had fled to countries such as Canada , and for military deserters , in Presidential
Proclamation 4313 . The conditions of the amnesty required that those reaffirm their allegiance to the United States and serve two years working in a public
service job or a total of two years service for those who had served less than two years of honorable service in the military . The program for the Return of
Vietnam Era Draft Evaders and Military Deserters established a Clemency Board to review the records and make recommendations for receiving a Presidential Pardon
and a change in Military discharge status . Full pardon for draft dodgers came in the Carter Administration . Administration officials ( edit ) Upon assuming
office , Ford inherited Nixon 's Cabinet . During Ford 's brief administration , all members were replaced except Secretary of State Kissinger and Secretary of
the Treasury William E. Simon . Ford 's dramatic reorganization of his Cabinet in the fall of 1975 has been referred to by political commentators as the ``
Halloween Massacre '' .
</item 16>

<item 17>
On September 16, 1974, President Gerald Ford issued Proclamation 4313, creating a conditional amnesty program for Vietnam-era draft evaders who had fled abroad
and military deserters. Participants had to reaffirm loyalty to the United States and complete public service or additional military service, depending on their
prior service. A Clemency Board reviewed cases and recommended pardons and changes to discharge status; full pardons for draft evaders came under President
Carter. Ford initially retained Nixon’s Cabinet, but
</item 17>

<item 18>
Draft lottery (1969)
Due to the heavy demand for military personnel , the United States required more than what the regular military could provide , causing the acceleration of the
draft . Between 1965 and 1972 the draft provided 2,215,000 service members to the U.S. military . Previously in the United States , during the War of 1812 ,
President Madison established a commission to recommend the best ways to raise military manpower ; to keep the draft or to institute a volunteer army . After
much debate within the Nixon administration and Congress , it was decided that an all - volunteer force was affordable , feasible , and would enhance the nation
's security . President Richard Nixon issued an executive order prescribing regulations for random selection by the United States Selective Service on November
26 , 1969 . In the 1960s anti-war movements started to occur in the U.S. , mainly among those on college campuses and in more leftist circles , especially those
who embraced the `` hippie '' lifestyle . College students were entitled to a deferment ( 2 - S status ) but were subject to the draft if they dropped out or
graduated . In 1967 , the number of U.S.
</item 18>

<item 19>
Draft lottery (1969)
( 1969 ) . `` The Cost of the Draft and the Cost of Ending the Draft '' . American Economic Review . 59 ( 3 ) . Jump up ^ Ifill , Gwen ( 13 February 1992 ) . ``
THE 1992 CAMPAIGN : New Hampshire ; Clinton Thanked Colonel in ' 69 For ' Saving Me From the Draft ' '' -- via NYTimes.com . ^ Jump up to : Rosenblatt , J.R. ;
Filliben , J.J. ( 1971 ) . `` Randomization and the Draft Lottery '' . Science . 171 : 306 -- 08 . doi : 10.1126 / science. 171.3968. 306 . Jump up ^ `` How the
U.S. Draft Works '' . HowStuffWorks. 2001 - 10 - 18 . Retrieved 2017 - 12 - 05 . External links ( edit ) Landscaper.net ( 2009 ) . The Military Draft and 1969
Draft Lottery for the Vietnam War . Last modified 2009 - 03 - 24 .
</item 19>

<item 20>
Gerald Ford
Other helicopters , having nowhere to land , were deliberately crash landed into the sea after dropping off their passengers , close to the ships , their pilots
bailing out at the last moment to be picked up by rescue boats . Many of the Vietnamese evacuees were allowed to enter the United States under the Indochina
Migration and Refugee Assistance Act . The 1975 Act appropriated $455 million toward the costs of assisting the settlement of Indochinese refugees . In all ,
130,000 Vietnamese refugees came to the United States in 1975 . Thousands more escaped in the years that followed . Mayaguez and Panmunjom ( edit ) North
Vietnam 's victory over the South led to a considerable shift in the political winds in Asia , and Ford administration officials worried about a consequent loss
of U.S. influence there . The administration proved it was willing to respond forcefully to challenges to its interests in the region on two occasions , once
when Khmer Rouge forces seized an American ship in international waters and again when American military officers were killed in the demilitarized zone ( DMZ )
between North and South Korea . The first crisis was the Mayaguez incident .
</item 20>
=== END ITEM id=08bd4a4bc1f884be ===

=== ITEM id=687f64995b46aee1 ===
Gold sentences and facts:
Sentence 0: The Celluloid Closet is a 1995 American documentary film directed and written by Rob Epstein and Jeffrey Friedman.
  Fact 0.0: The Celluloid Closet is a 1995 American documentary film.
  Fact 0.1: The Celluloid Closet was directed by Rob Epstein and Jeffrey Friedman.
  Fact 0.2: The Celluloid Closet was written by Rob Epstein and Jeffrey Friedman.
Sentence 1: Station to Station is the 2014 film of Doug Aitken's 2013 "Nomadic Happening", the film is made up of 62 one-minute films.
  Fact 1.0: Station to Station is the 2014 film of Doug Aitken's 2013 "Nomadic Happening".
  Fact 1.1: The film Station to Station is made up of 62 one-minute films.

Retrieved items:
<item 1>
Information (Berlin album)
Information is the first album by Berlin, released in 1980 by Vinyl Records.

 It was recorded during the period when Terri Nunn had temporarily left the band to pursue an acting career and Virginia Macolino performed the lead vocals.

 Several songs were written by previous lead singer Toni Childs who went solo prior to the album's release.
</item 1>

<item 2>
From the Sea to the Land Beyond
From The Sea to the Land Beyond: Britain's Coast on Film is a documentary feature film directed by Penny Woolcock, with an original soundtrack by British
indie-rock band British Sea Power.

 The project was originally produced by Crossover and Sheffield Doc/Fest as part of The Space project from the BBC and the Arts Council England.

 The film was edited by Alex Fry.
</item 2>

<item 3>
Two Weeks Notice
Two Weeks Notice is a 2002 Australian-American romantic comedy film starring Hugh Grant and Sandra Bullock.

 The film was written and directed by Marc Lawrence, who had previously scripted two other box-office hits for Bullock, "Miss Congeniality" and "Forces of
Nature".

 Although critical response was mixed, the film received a successful box office run, both in the United States and globally.
</item 3>

<item 4>
I Shot Andy Warhol
I Shot Andy Warhol is a 1996 American-British independent film about the life of Valerie Solanas and her relationship with the artist Andy Warhol.

 The film marked the debut of Canadian director Mary Harron.

 The film stars Lili Taylor as Valerie, Jared Harris as Andy Warhol, and Martha Plimpton as Valerie's friend Stevie.

 Stephen Dorff plays Warhol superstar Candy Darling.

 John Cale of The Velvet Underground wrote the film's score despite protests from former band member Lou Reed.

 Yo La Tengo plays an anonymous band that is somewhat reminiscent of the group.
</item 4>

<item 5>
Romance of Celluloid
The Romance of Celluloid is a 1937 short black and white documentary film, narrated by Frank Whitbeck, which goes behind the scenes to look at the manufacture
of film and the making of motion pictures.

 The film was the first of the studio's "Romance of Celluloid" series, which also included;
</item 5>

<item 6>
From the Screen to Your Stereo
From the Screen to Your Stereo is an EP by A New Found Glory (now New Found Glory) released on 28 March 2000 by Drive-Thru Records.

 All the tracks are covers of songs from motion picture soundtracks.

 The album was pressed on 10" vinyl and released in three different colors: light marble blue, marble red, and white.

 The vinyl pressing featured a bonus track.

 In 2002, the album was released on a non-US split with the Japanese band Nicotine entitled Movie Addiction, where on this split, Nicotine also covered songs
from movies.

 In 2007 the band released a follow up, this time a full-length album titled "From the Screen to Your Stereo Part II".
</item 6>

<item 7>
Commit This to Memory
Commit This to Memory is the second studio album by American rock band Motion City Soundtrack.

 Produced by Mark Hoppus, the album was released on June 7, 2005, in the United States by Epitaph Records.

 Motion City Soundtrack, formed in 1997, had first found success with their debut album, "I Am the Movie" (2002).

 The band toured in the interim years, creating positive word-of-mouth.

 In 2004, the band joined Blink-182 on the road for a string of shows, which led to their bassist, Mark Hoppus, joining the band in the studio for his first
producing effort.
</item 7>

<item 8>
High Octane Cult
High Octane Cult is a United States and Japan greatest hits compilation featuring every single The Cult had released at the time, with the additional "Beauty's
on the Street" and "In the Clouds".

 It was released by The Cult's then record company Beggars Banquet Records without The Cult's participation.

 In the years since its release, singer Ian Astbury and guitarist Billy Duffy have occasionally been vocal about their dislike of this release, with Astbury
calling it "sad" on their official website in 2006.

 Beggars Banquet had planned on using handmade drawings by Ian Astbury for the album's artwork, but when the drawings were lost, the record company subsequently
replaced it with less than stellar car photos, and the band photo from The Cult's "Sonic Temple" record was used in the jacket sleeve, along with a short bio
about the band, which guitarist Billy Duffy publicly expressed his disapproval about.
</item 8>

<item 9>
Love in Motion (song)
"Love in Motion" is the first new material released by the Australian rock synthpop band Icehouse as a 7" vinyl single-only in October 1981 on Regular Records
for the Australian market.

 The band had been known as Flowers until 27 June 1981 after which they changed their name to Icehouse, they had signed to Chrysalis Records and most of
Flowers' material was released under the new name into Europe, UK and US markets.

 "Love in Motion" peaked at #10 on the Australian singles charts.

 The B-side, "Goodnight, Mr. Matthews" was included on the 1982 album "Primitive Man" with "Love in Motion" included on the Chrysalis Records US / European
versions of the album, the UK 1983 version of the album was re-titled "Love in Motion".
</item 9>

<item 10>
The First Collage
The First Collage is the debut and first EP by Yang Yo-seob, released on November 26, 2012.
</item 10>

<item 11>
The Celluloid Closet
The Celluloid Closet is a 1995 American documentary film directed and written by Rob Epstein and Jeffrey Friedman.

 The film is based on Vito Russo's book of the same name first published in 1981 and on lecture and film clip presentations he gave in 1972–1982.

 Russo had researched the history of how motion pictures, especially Hollywood films, had portrayed gay, lesbian, bisexual and transgender characters.
</item 11>

<item 12>
The Boxer (Kele Okereke album)
The Boxer is the debut solo album by Kele Okereke, the lead singer of British indie rock band Bloc Party.

 Okereke released the album under the professional name of Kele on 21 June 2010.

 As promotion, he uploaded the songs "Rise" and "Walk Tall" to his personal website on 13 May.

 The first single from "The Boxer" was "Tenderoni", released on 14 June, and the second, "Everything You Wanted", on 16 August.

 The album's third single "On The Lam" was released on 25 October.
</item 12>

<item 13>
Panic Stations (album)
Panic Stations is the sixth and final studio album by American rock band Motion City Soundtrack.

 Produced by John Agnello, the album was released on September 18, 2015 by Epitaph Records.

 Following an extended touring cycle in which the group performed several past albums in full, Motion City Soundtrack lost one of its longest-serving members:
drummer Tony Thaxton, who resigned from the group in 2013.

 The band continued to tour with new drummer Claudio Rivera over the ensuing year while writing new material for a sixth album.
</item 13>

<item 14>
Graph query row:
film: The Celluloid Closet
release_date_or_year: 1995
relationship: None
connected_film: Station to Station
connected_release_date_or_year: 2014
</item 14>

<item 15>
18 Doughty Street
18 Doughty Street was a British political Internet-based broadcaster that hosted a webcast as its chief product.

 It began broadcasting at 18:55 on 10 October 2006, from its studio at 18 Doughty Street in the Bloomsbury area of London, and ceased broadcasting at 23:00 on
Thursday 8 November 2007.

 It claimed to be Britain's first Internet-based TV station.
</item 15>

<item 16>
Hard to Explain
"Hard to Explain" is the first single from New York garage rock band The Strokes (their only previously released material was "The Modern Age" EP).

 It was released first in the UK and was later released in the US with different album artwork.

 (The UK version has a photo of two chairs, one red and one black, facing the camera.

 The chairs appear to be in a diner or restaurant of some sort.)

 Because this single is the first from their debut LP "Is This It", "Hard to Explain" made the anticipation for the album proper very high, and when "Is This
It" did come out it was widely hailed as one of the best of the year.

 The B-side of this single, "New York City Cops" was omitted from the US version of the album in the wake of the September 11 attacks on the World Trade Center
(the chorus to the song contains the lines "New York City cops/They ain't too smart").
</item 16>

<item 17>
Metro Station (band)
Metro Station is an American pop rock band that was formed in Los Angeles by Trace Cyrus and Mason Musso.

 In late 2006, the band signed a recording contract with Columbia Records and RED Ink Records.

 The band is best known for the Top 10 "Billboard" hit single "Shake It" from the group's self-titled debut album.

 In 2010, tension between Cyrus and Musso caused the band to go on hiatus.

 In 2011 the band returned, however it was announced that Cyrus was no longer a part of the group and Musso had purchased the rights to the name.

 An EP entitled "Middle of the Night" was released in 2013, which was led by the single "Every Time I Touch You".

 In 2014 Cyrus and a new drummer, Spencer Steffan came to the band and a new single entitled "Love & War" was released.

 In 2015, the band released a second full-length album titled "Savior".
</item 17>

<item 18>
Station to Station (film)
Station to Station is the 2014 film of Doug Aitken's 2013 "Nomadic Happening", the film is made up of 62 one-minute films.

 It was distributed internationally in 2015 following its release at the Sundance Film Festival.
</item 18>

<item 19>
The Ipcress File (film)
The Ipcress File is a 1965 British espionage film directed by Sidney J. Furie, starring Michael Caine and featuring Guy Doleman and Nigel Green.

 The screenplay by Bill Canaway and James Doran was based on Len Deighton's novel, "The IPCRESS File" (1962).

 It has won critical acclaim and a BAFTA award for best British film.

 In 1999 it was included at number 59 on the BFI list of the 100 best British films of the 20th century.
</item 19>

<item 20>
The Flowers of Romance (band)
The Flowers of Romance were an early punk band, formed in mid-1976 by Jo Faull and Sarah Hall.

 The band never played live or released any recordings, and, like London SS and Masters of the Backside, are more famed for the number of band members that
later became well known, including: Sid Vicious of the Sex Pistols, Keith Levene (an early member of The Clash and later of Public Image Ltd) and Palmolive and
Viv Albertine, who went on to play in The Slits.

 Despite never playing live, they were interviewed by a fanzine named "SKUM", in which Sid Vicious proclaimed "I'll just be the yob that I am now".
</item 20>
=== END ITEM id=687f64995b46aee1 ===
