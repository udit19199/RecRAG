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

=== ITEM id=f0460241675b6ec7 ===
Gold sentences and facts:
Sentence 0: The Battle of Lake Erie , sometimes called the Battle of Put - in - Bay , was fought on 10 September 1813 , in Lake Erie off the coast of Ohio during the War of 1812 . Nine vessels of the United States Navy defeated and captured six vessels of the British Royal Navy . This ensured American control of the lake for the rest of the war , which in turn allowed the Americans to recover Detroit and win the Battle of the Thames to break the Indian confederation of Tecumseh . It was one of the biggest naval battles of the War of 1812 .
  Fact 0.0: The Battle of Lake Erie is sometimes called the Battle of Put-in-Bay.
  Fact 0.1: The Battle of Lake Erie was fought on 10 September 1813.
  Fact 0.2: The Battle of Lake Erie was fought in Lake Erie off the coast of Ohio.
  Fact 0.3: The Battle of Lake Erie was fought during the War of 1812.
  Fact 0.4: Nine vessels of the United States Navy defeated six vessels of the British Royal Navy in the Battle of Lake Erie.
  Fact 0.5: Nine vessels of the United States Navy captured six vessels of the British Royal Navy in the Battle of Lake Erie.
  Fact 0.6: The Battle of Lake Erie ensured American control of the lake for the rest of the War of 1812.
  Fact 0.7: The Battle of Lake Erie allowed the Americans to recover Detroit.
  Fact 0.8: The Battle of Lake Erie allowed the Americans to win the Battle of the Thames.
  Fact 0.9: Winning the Battle of the Thames broke the Indian confederation of Tecumseh.
  Fact 0.10: The Battle of Lake Erie was one of the biggest naval battles of the War of 1812.

Retrieved items:
<item 1>
Battle of Lake Erie
Battle of Lake Erie - wikipedia Battle of Lake Erie Jump to : navigation , search Battle of Lake Erie Part of the War of 1812 Battle of Lake Erie by William
Henry Powell , painted 1865 , shows Oliver Hazard Perry transferring from Lawrence to Niagara Date 10 September 1813 Location Lake Erie , near Put - in - Bay ,
Ohio Result Decisive American victory Belligerents United States United Kingdom Commanders and leaders Oliver Hazard Perry Jesse Elliot Robert Heriot Barclay
Robert Finnis Strength 5 schooners 3 brigs 1 sloop 2 ships 1 brig 2 schooners 1 sloop Casualties and losses 27 killed 96 wounded 1 brig severely damaged 41
killed 93 wounded 306 captured entire squadron captured Detroit frontier Tippecanoe Fort Mackinac ( 1812 ) Brownstown Maguaga Fort Dearborn Detroit Fort
Harrison Fort Wayne Wild Cat Creek Mississinewa Frenchtown Africa Point Fort Meigs Fort Stephenson Lake Erie Thames Longwoods Prairie du Chien Campbell Island
Mackinac Island ( 1814 ) Lake Huron Malcolm 's Mills Naval campaigns of the War of 1812 Atlantic Ocean USS Essex vs HMS Alert USS Constitution vs HMS
</item 1>

<item 2>
Battle of Lake Erie
Naval campaigns of the War of 1812 Atlantic Ocean USS Essex vs HMS Alert USS Constitution vs HMS Guerriere Capture of HMS Frolic USS United States vs HMS
Macedonian USS Constitution vs HMS Java Sinking of HMS Peacock Rappahannock River Capture of USS Chesapeake Capture of HMS Dominica Capture of USS Argus Capture
of HMS Boxer Capture of USS Frolic Capture of HMS Epervier Sinking of HMS Reindeer Sinking of HMS Avon Fayal Capture of USS President Capture of HMS Cyane and
HMS Levant Capture of HMS Penguin Capture of East India Company ship Nautilus East Coast Chesapeake Bay Alexandria Baltimore Hampden Fort Peter Great Lakes /
Saint Lawrence River Lake Ontario 1st Sacket 's Harbor York Fort George 2nd Sacket 's Harbor Lake Erie Fort Oswego Lake Huron Lake Champlain West Indies / Gulf
Coast La Guaira 1st Fort Bowyer Action of 13 December 1814 Lake Borgne New Orleans Fort St.
</item 2>

<item 3>
Battle of Lake Erie
Fort Bowyer Action of 13 December 1814 Lake Borgne New Orleans Fort St. Philip 2nd Fort Bowyer Pacific Ocean James Island Charles Island Nuku Hiva Downes
Expedition Porter Expedition Typee Valley Valparaiso ( Capture of USS Essex ) Seringapatam Mutiny Action of 9 May 1814 The Battle of Lake Erie , sometimes
called the Battle of Put - in - Bay , was fought on 10 September 1813 , in Lake Erie off the coast of Ohio during the War of 1812 . Nine vessels of the United
States Navy defeated and captured six vessels of the British Royal Navy . This ensured American control of the lake for the rest of the war , which in turn
allowed the Americans to recover Detroit and win the Battle of the Thames to break the Indian confederation of Tecumseh . It was one of the biggest naval
battles of the War of 1812 .
</item 3>

<item 4>
Battle of Lake Erie
Michaels Raid on Havre de Grace Massachusetts Battle of Hampden New York Battle of Big Sandy Creek Battle of Buffalo Battle of Ogdensburg Battle of Plattsburgh
Capture of Fort Niagara Raid on Black Rock Second Battle of Sacket 's Harbor Ohio Battle of Fort Stephenson Copus massacre Siege of Fort Meigs Virginia Battle
of Craney Island Raid on Alexandria Skirmish at Farnham Church Battle of Rappahannock River U.S. territories Alabama Battles of Fort Bowyer Illinois Battle of
Fort Dearborn Battle of Rock Island Rapids Siege of Prairie du Chien Indiana Battle of the Mississinewa Battle of Tippecanoe Battle of Wild Cat Creek Siege of
Fort Harrison Siege of Fort Wayne Michigan Battle of Brownstown Battle of Frenchtown Battle of Mackinac Island Battle of Maguaga Siege of Detroit Siege of Fort
Mackinac Mississippi Battle of Burnt Corn Battle of Callabee Creek Canoe Fight Battle of Holy Ground Battle of Horseshoe Bend Battle of Talladega Battle of
Tallushatchee Battles of Emuckfaw and Enotachopo Creek Fort Mims massacre Kimbell -- James Massacre Missouri Battle of Credit Island Battle of the Sink Hole
British North America Lower Canada Battle of
</item 4>

<item 5>
Battle of Lake Erie
It was one of the biggest naval battles of the War of 1812 . Contents ( hide ) 1 Background 1.1 1812 1.2 1813 1.3 Blockades of Presque Isle and Amherstburg 2
Battle 3 Casualties 4 Aftermath 5 Reconstructions and memorials 6 Reasons for the American victory 7 Order of battle 8 Footnotes 9 Notes 10 References 11
Further reading 12 External links Background ( edit ) 1812 ( edit ) When the war broke out , the British immediately seized control of Lake Erie . They already
had a small force of warships there : the sloop - of - war Queen Charlotte and the brig General Hunter . The schooner Lady Prevost was under construction and
was put into service a few weeks after the outbreak of war . These vessels were controlled by the Provincial Marine , which was a military transport service and
not a naval service . Nevertheless , the Americans lacked any counter to the British armed vessels .
</item 5>

<item 6>
Battle of Lake Erie
The Americans lost 27 killed and 96 wounded , of whom 2 later died . Of the vessels involved , the three most battered ( the American brig Lawrence and the
British ships Detroit and Queen Charlotte ) were converted into hospital ships . A gale swept the lake on 13 September and dismasted Detroit and Queen Charlotte
, further shattering the already battered ships . Once the wounded had been ferried to Erie , Lawrence was restored to service for 1814 , but the two British
ships were effectively reduced to hulks . Aftermath ( edit ) This section needs additional citations for verification . Please help improve this article by
adding citations to reliable sources . Unsourced material may be challenged and removed . ( September 2017 ) ( Learn how and when to remove this template
message ) Perry 's vessels and prizes were anchored and hasty repairs were underway near West Sister Island when Perry composed his now famous message to
Harrison . Scrawled in pencil on the back of an old envelope , Perry wrote : Dear General : We have met the enemy and they are ours . Two ships , two brigs ,
one schooner and one sloop .
</item 6>

<item 7>
Battle of Lake Erie
Nevertheless , the Americans lacked any counter to the British armed vessels . The only American warship on Lake Erie , the brig Adams , was not ready for
service at the start of the war , and when the American army of Brigadier General William Hull abandoned its invasion of Canada , Adams was pinned down in
Detroit by the British batteries at Sandwich on the Canadian side of the Detroit River . The British Major - General Isaac Brock used his control of the lake to
defeat Hull 's army at the Siege of Detroit , by cutting the American supply lines and rapidly transferring himself and some reinforcements to Amherstburg from
where they launched a successful landing on the American side of the Detroit River . The British took Adams when Detroit was surrendered , renaming her Detroit
. Together with the brig Caledonia , which had been commandeered from the Canadian North West Company , she was boarded and captured near Fort Erie on 9 October
, by American sailors and soldiers led by Lieutenant Jesse Elliot . Detroit ran aground on an island in the middle of the Niagara River and was set on fire to
prevent her being recaptured . Caledonia was taken to the navy yard at Black Rock and commissioned into the United States Navy .
</item 7>

<item 8>
Battle of Lake Erie
James Massacre Missouri Battle of Credit Island Battle of the Sink Hole British North America Lower Canada Battle of the Chateauguay First Battle of Lacolle
Mills Second Battle of Lacolle Mills Upper Canada Battle of Beaver Dams Battle of Chippawa Battle of Cook 's Mills Battle of Crysler 's Farm Battle of Fort
George Battle of Frenchman 's Creek Battle of Longwoods Battle of Lundy 's Lane Battle of Malcolm 's Mills Battle of Queenston Heights Battle of Stoney Creek
Battle of the Thames Battle of York Capture of Fort Erie Raid on Elizabethtown Raid on Port Dover Raid on Gananoque Siege of Fort Erie Spanish Empire Spanish
Florida Battle of Pensacola Naval battles Atlantic Ocean Capture of HMS Boxer Capture of HMS Cyane Capture of HMS Epervier Capture of HMS Frolic Capture of HMS
Penguin Capture of HMS Dominica Capture of USS Argus Capture of USS Chesapeake Capture of USS President Chesapeake Bay Flotilla USS Constitution vs HMS Java
Sinking of HMS Avon Battle of Fayal Sinking of HMS Peacock Sinking of HMS Reindeer USS Constitution vs HMS Guerriere USS United States vs HMS Macedonian
Caribbean Sea Battle of La Guaira Great Lakes Battle of Lake Erie
</item 8>

<item 9>
Battle of Lake Erie
The weather was hazy , and he missed them . During July and August , Barclay received two small vessels , the schooner Chippeway and the sloop Little Belt ,
which had been reconstructed at Chatham on the Thames River and attempted to complete the ship - rigged corvette HMS Detroit at Amherstburg . Because the
Americans controlled Lake Ontario and occupied the Niagara Peninsula in early 1813 , supplies for Barclay had to be carried overland from York . The American
victory earlier in the year at the Battle of York resulted in the guns ( 24 - pounder carronades ) intended for Detroit falling into American hands . Detroit
had to be completed with a miscellany of guns from the fortifications of Amherstburg . Barclay claimed at his court martial that these guns lacked flintlock
firing mechanisms and matches , and that they could be fired only by snapping flintlock pistols over powder piled in the vent holes . Barclay repeatedly
requested men and supplies from Commodore James Lucas Yeo , commanding on Lake Ontario , but received very little .
</item 9>

<item 10>
Battle of Lake Erie
USS United States vs HMS Macedonian Caribbean Sea Battle of La Guaira Great Lakes Battle of Lake Erie Battle of Fort Oswego Engagements on Lake Huron
Engagements on Lake Ontario First Battle of Sacket 's Harbor Gulf Coast Action of 13 December 1814 Battle of Lake Borgne Pacific Ocean Action off James Island
Action off Charles Island Nuku Hiva Campaign Battle of Valparaiso ( Capture of USS Essex ) See also : American Indian Wars , Creek War , Napoleonic Wars , and
Tecumseh 's War Portal definition textbooks quotes source texts media news stories Coordinates : 41 ° 39 ′ 44 '' N 82 ° 49 ′ 30 '' W ﻿ / ﻿ 41.66222 ° N 82.82500
° W ﻿ / 41.66222 ; - 82.82500 Retrieved from `` https://en.wikipedia.org/w/index.
</item 10>
=== END ITEM id=f0460241675b6ec7 ===

=== ITEM id=96e022c40e731754 ===
Gold sentences and facts:
Sentence 0:  The tour accompanied the release of the piano-based album "In the Running" and featured pared-back versions of his hits, album tracks, and The Beatles cover "Come Together".
  Fact 0.0: The tour accompanied the release of the piano-based album 'In the Running'.
  Fact 0.1: The tour featured pared-back versions of his hits.
  Fact 0.2: The tour featured pared-back versions of his album tracks.
  Fact 0.3: The tour featured a pared-back version of The Beatles cover 'Come Together'.
Sentence 1:  The song reached the top of the charts in the United States and peaked at No. 4 in the United Kingdom.
  Fact 1.0: The song reached the top of the charts in the United States.
  Fact 1.1: The song peaked at No. 4 in the United Kingdom.

Retrieved items:
<item 1>
Don't Stop Believing (TV series)
Don't Stop Believing is a British television talent show that aired on Channel 5 in summer 2010.

 It was inspired by the musical comedy-drama "Glee", which airs in the United States on the Fox network.

 The series featured live shows in which musical performance groups competed against each other, with viewers voting on the winner.

 Solo singers were also sought to join a group to represent the United Kingdom on the American glee club circuit.

 The show was hosted by Emma Bunton, and judged by Anastacia, Duncan James, Tamzin Outhwaite and Charles "Chucky" Klapow.

 The programme was shown in simulcast on Irish TV channel 3e and repeated a week later on parent channel TV3 Ireland.

 The show was not renewed for a second series due to low ratings.
</item 1>

<item 2>
On Top of Old Smoky
"On Top of Old Smokey" is a traditional folk song of the United States.

 As recorded by The Weavers, the song reached the pop music charts in 1951.

 It is catalogued as Roud Folk Song Index No. 414.

 In one version the first verse is the following; for more on the words see below.
</item 2>

<item 3>
Back in the High Life Again
"Back in the High Life Again" is a 1986 single written by Steve Winwood and Will Jennings and performed by Winwood.

 The single was included on his album "Back in the High Life" and included backing vocals by James Taylor as well as a prominent mandolin played by Winwood.

 "Back in the High Life Again" was Winwood's second number one on the Adult Contemporary chart.

 The single stayed at number one for three weeks and went to number 13 on the "Billboard" Hot 100.
</item 3>

<item 4>
Live Acoustic America
Live Acoustic America is an acoustic live recording of classic Howard Jones songs, released in 1996.

 It was recorded in Los Angeles to a sell out crowd and features Carol Steele on percussion.

 The acoustic tour travelled the world, with Jones playing venues in Europe, the USA and Jamaica.

 The tour accompanied the release of the piano-based album "In the Running" and featured pared-back versions of his hits, album tracks, and The Beatles cover
"Come Together".
</item 4>

<item 5>
25 or 6 to 4
"25 or 6 to 4" is a song written by the American musician Robert Lamm, one of the founding members of the rock/jazz fusion band Chicago.

 It was recorded in 1969 for their second album, "Chicago", with Peter Cetera on lead vocals.

 The album was released in January 1970 and the song was edited and released as a single in June of that same year, climbing to number four on the U.S.
"Billboard" Hot 100 chart and number seven on the UK Singles Chart.

 It was the band's first song to reach the top five in the U.S.

 This recording features an electric guitar solo using a wah-wah pedal by Chicago guitarist Terry Kath, and a lead vocal line in Aeolian mode.

 It has been included in numerous Chicago compilation albums.
</item 5>

<item 6>
Standing at the Sky's Edge
Standing at the Sky's Edge is the seventh studio album from English musician Richard Hawley, released in the UK on 7 May 2012 and in the US on 28 August 2012.

 The album is markedly different from Hawley's previous efforts, often relinquishing softer instrumentation in favour of squalling guitars.

 As with all of Hawley's previous albums, the title obliquely refers to a location in his native city of Sheffield, in this case Skye Edge, a hillside area with
views over the city centre and formerly known for its crime-ridden estates but largely redeveloped in the mid-2000s.
</item 6>

<item 7>
You Keep Me Hangin' On
"You Keep Me Hangin' On" is a 1966 song written and composed by Holland–Dozier–Holland.

 It first became a popular "Billboard" Hot 100 number one hit for the American Motown group The Supremes in late 1966.

 The rock band Vanilla Fudge covered the song a year later and had a top ten hit with their version.

 British pop singer Kim Wilde covered "You Keep Me Hangin' On" in 1986, bumping it back to number one on the "Billboard" Hot 100 in June 1987.

 The single reached number one by two different musical acts in America.

 In the first 32 years of the "Billboard" Hot 100 rock era, “You Keep Me Hangin' On” became one of only six songs to achieve this feat.

 In 1996, country music singer Reba McEntire's version reached number 2 on the US "Billboard" Hot Dance Club Play chart.
</item 7>

<item 8>
One Acoustic Night
One Acoustic Night is the third album live by the German hard rock band Bonfire.

 It was released in 2005 by E-M-S Music and is a two-disc album that is a live acoustic performance in Germany.

 It also features a studio song dedicated to the victims of the tsunami disaster in Thailand, recorded in English, German and Spanish.

 Chris Limburg and Thomas Streck were guest musicians that helped with the live performance, which is all in German.

 A DVD was released at the same time of the acoustic performance.
</item 8>

<item 9>
Come Together
"Come Together" is a song by the Beatles written primarily by John Lennon and credited to Lennon–McCartney.

 The song is the opening track on the album "Abbey Road" and was also released as a single coupled with "Something".

 The song reached the top of the charts in the United States and peaked at No. 4 in the United Kingdom.
</item 9>

<item 10>
Abbey Road, London
Abbey Road is a thoroughfare in the borough of Camden and the City of Westminster in London, running roughly northwest to southeast through St. John's Wood,
near Lord's Cricket Ground.

 It is part of the B507 road.

 This road is best known for the Abbey Road Studios and the 1969 album, "Abbey Road", by The Beatles.
</item 10>

<item 11>
Swear It Again
"Swear It Again" is a song by Irish boy band Westlife.

 It was released on April 12, 1999 in the United Kingdom and on February 25, 2000 in the United States as the first single from their self-titled debut album
Westlife (1999).

 It peaked at number one in the UK Singles Chart for two weeks in May 1999.

 It moved to 182,000 units in the first two weeks of its release and spent 13 weeks on the charts.

 This made it the first of fourteen UK number-one singles.

 To date, "Swear It Again" is Westlife's only single to have charted in the U.S., peaking at number 20 on the Billboard Hot 100 and ranking number 75 on the
"Billboard" Hot 100 Year End Charts, in 2000.

 The song was performed live on "Miss Teen USA 2000".
</item 11>

<item 12>
Range Life (song)
The single was not commercially released in the USA; it was issued by the band's UK label at the time, Big Cat.

 Both B-sides are outtakes from the "Crooked Rain, Crooked Rain" sessions and are included on the 2004 of that album.

 This song was one of many to be included in the group's greatest hits album "".
</item 12>

<item 13>
A Little Time
"A Little Time" is a song by The Beautiful South, and is the band's only single to reach number 1 in the UK Singles Chart.

 It consists of a duet featuring vocalists Dave Hemingway and Briana Corrigan.
</item 13>

<item 14>
Grow Some Funk of Your Own
"Grow Some Funk of Your Own" is a song by Elton John.

 It was released as a single in 1976 and comes from his album "Rock of the Westies".

 It shared its A-side status with "I Feel Like a Bullet (In the Gun of Robert Ford)".

 The song is considered to be one of John's heavier rock songs.

 The song went to #14 on the "Billboard" Hot 100, but in Britain broke a five-year run of successful singles by failing to reach the Top 50 despite extensive
radio play.

 Although the singles chart listed only "Funk" and not "Bullet", the latter song was given equal billing in later "Billboard" singles chart books.
</item 14>

<item 15>
Live in Old Smokey
Live in Old Smokey is a live CD by English singer/songwriter Linda Lewis recorded at Ronnie Scott's in London and issued in 2006.
</item 15>

<item 16>
McLemore Avenue
McLemore Avenue is a 1970 album by Booker T. & the M.G.s, consisting entirely of mostly instrumental covers of songs from the Beatles' album "Abbey Road"
(released only months earlier, in September 1969).

 The title and cover are an homage to the Beatles album, 926 East McLemore Avenue being the address of the Stax Studios in Memphis, as Abbey Road was for EMI
Studios in London, which was soon renamed Abbey Road Studios.
</item 16>

<item 17>
Basie's Beatle Bag
Basie's Beatle Bag is a 1966 studio album by Count Basie and his orchestra, arranged by Chico O'Farrill.

 Basie released a second album of Beatles songs, "Basie on the Beatles", in 1969.
</item 17>

<item 18>
Beatles (song)
"Beatles", written by Sven Olov Bagge and Claes Bure, was the song that, performed by Swedish dansband Forbes, won the Swedish Melodifestivalen 1977.

 The song's lyrics are about the popular 1960s British rock group the Beatles and include the phrase "Yeah, yeah, yeah" as an homage to the Beatles song "She
Loves You".

 Forbes took the song to the United Kingdom for the Eurovision Song Contest 1977, with Anders Berglund as conductor.

 The audience cheered at the song, not unexpectedly since the contest took place in the United Kingdom, but the jury had another opinion.

 The song finished last, with only two points, from West Germany.
</item 18>

<item 19>
Basie on the Beatles
Basie on the Beatles is an album by pianist and bandleader Count Basie featuring performances recorded in late 1969 and released on the short-lived Happy Tiger
label.

 It was Basie's second album of Beatles' compositions following 1966's "Basie's Beatle Bag" and featured liner notes by Ringo Starr.
</item 19>

<item 20>
Baby, Stop Crying
"Baby, Stop Crying" is a song written by Bob Dylan, released in the summer of 1978 as a single and in a longer album version on "Street Legal".

 It was performed live only during his big-band worldwide tour of 1978.

 The song charted at #13 in the UK and was a top-ten song in much of Europe, although it failed to chart in the United States.
</item 20>
=== END ITEM id=96e022c40e731754 ===

=== ITEM id=577ede723f136aac ===
Gold sentences and facts:
Sentence 0: In the United States , there is an Animal Welfare Act that was produced in 1966 . This law protects animals in acts of research , transportation , and sale . Generally , animals are protected from any torture , neglect , or killing . There have been many amendments made towards this act to keep it updated . In order to be charged for animal abuse , there has to be prosecution and a trial . While there is only one act covering the entire United States , there are more current laws surrounding animal rights , which vary by state . Even though there are policies and severe consequences , the laws are not normally enforced with as much force or timeliness as regular crime .
  Fact 0.0: In the United States, there is an Animal Welfare Act.
  Fact 0.1: The Animal Welfare Act was produced in 1966.
  Fact 0.2: The Animal Welfare Act protects animals in acts of research, transportation, and sale.
  Fact 0.3: Under the Animal Welfare Act, animals are generally protected from any torture, neglect, or killing.
  Fact 0.4: Many amendments have been made to the Animal Welfare Act to keep it updated.
  Fact 0.5: To be charged for animal abuse, there has to be prosecution and a trial.
  Fact 0.6: Only one act covers the entire United States.
  Fact 0.7: There are more current laws surrounding animal rights, and these laws vary by state.
  Fact 0.8: There are policies and severe consequences for animal abuse.
  Fact 0.9: Animal abuse laws are not normally enforced with as much force or timeliness as regular crime.

Retrieved items:
<item 1>
Animal rights movement
.. Movement Groups Animal Aid Animal Legal Defense Fund Animal Liberation Front British Union for the Abolition of Vivisection Centre for Animals and Social
Justice Chinese Animal Protection Network Direct Action Everywhere Farm Animal Rights Movement Great Ape Project Hunt Saboteurs Association In Defense of
Animals Korea Animal Rights Advocates Last Chance for Animals Mercy for Animals New England Anti-Vivisection Society Oxford Centre for Animal Ethics Oxford
Group People for the Ethical Treatment of Animals United Poultry Concerns more ... Parties AAEVP ( Canada ) Animal Justice Party ( Australia ) Animal Welfare
Party ( UK ) PACMA ( Spain ) Party for the Animals ( Netherlands ) Partito Animalista Italiano ( Italy ) Tierschutzpartei ( Germany ) V - Partei3 ( Germany )
People -- Animals -- Nature ( Portugal ) more ... Media Books Animals ' Rights : Considered in Relation to Social Progress ( 1894 ) Animals , Men and Morals (
1971 ) Animal Liberation ( 1975 ) The Case for Animal Rights ( 1983 ) The Lives of Animals ( 1999 ) Striking at the Roots ( 2008 ) An American Trilogy ( 2009 )
more ...
</item 1>

<item 2>
Animal rights movement
ISSN 1187 - 7863 . doi : 10.1007 / s10806 - 015 - 9593 - 4 . ^ Jump up to : Wrenn , Corey Lee ( 2014 - 04 - 01 ) . `` Abolition Then and Now : Tactical
Comparisons Between the Human Rights Movement and the Modern Nonhuman Animal Rights Movement in the United States '' . Journal of Agricultural and Environmental
Ethics. 27 ( 2 ) : 177 -- 200 . ISSN 1187 - 7863 . doi : 10.1007 / s10806 - 013 - 9458 - 7 . ^ Jump up to : Evans , Erin ( 2010 - 07 - 01 ) . `` Constitutional
Inclusion of Animal Rights in Germany and Switzerland : How Did Animal Protection Become an Issue of National Importance ? '' . Society & Animals . 18 ( 3 ) :
231 -- 250 . ISSN 1568 - 5306 . doi : 10.1163 / 156853010X510762 . Jump up ^ `` Ethics : Animals . ''
</item 2>

<item 3>
Animal rights movement
In the United States , there is an Animal Welfare Act that was produced in 1966 . This law protects animals in acts of research , transportation , and sale .
Generally , animals are protected from any torture , neglect , or killing . There have been many amendments made towards this act to keep it updated . In order
to be charged for animal abuse , there has to be prosecution and a trial . While there is only one act covering the entire United States , there are more
current laws surrounding animal rights , which vary by state . Even though there are policies and severe consequences , the laws are not normally enforced with
as much force or timeliness as regular crime . Strategy and Tactical repertoires ( edit ) Use of New information communication technologies ( ICTs ) ( edit )
New media , such as the Internet and email , have been used by Animal Rights Movement actors and countermovement actors in a variety of capacities . Radical
factions in the movement rely on websites , blogs , podcasts , videos , and online forums to engage in vegan outreach and other mobilization efforts and build
alliances , thus overcoming exclusion by dominant factions . The use of Internet has allowed the animal rights movement to spread transnationally .
</item 3>

<item 4>
Animal rights movement
Animal rights movement - wikipedia Animal rights movement Jump to : navigation , search This article is about the social movement . For the concept , see Animal
rights . For other uses , see Animal liberation ( disambiguation ) . The animal rights movement , sometimes called the animal liberation movement , animal
personhood , or animal advocacy movement , is a social movement which seeks an end to the rigid moral and legal distinction drawn between human and non-human
animals , an end to the status of animals as property , and an end to their use in the research , food , clothing , and entertainment industries . It is one of
the few examples of a social movement that was created , and is to a large extent sustained academically , by philosophers .
</item 4>

<item 5>
Animal rights movement
It has been noted that the power of the animal rights movement in the United States is centralized in professionalized nonprofit organizations that prefer
moderated goals of welfare reform and tend to be isomorphic . The abolitionist faction diagnoses the problem as one of nonhuman animal use , offers a prognosis
including vegan outreach , and employ action frames including a rational and theoretic focus . Gary Francione , a leader in abolitionism , formed his approach
in response to the traditional movement 's focus on policy reform . Members of the abolitionist faction view policy reform as counterproductive and rely on
nonviolent education and moral suasion in their repertoire of contention . They see the promotion of veganism as a low - opportunity cost means of creating an
antispeciesist culture and posing an economic threat to the animal agriculture industrial complex . The direct action or militant faction includes in its
repertoire of contention property damage , open releases , intimidation , and direct violence . With these , they offer a prognosis to the problem of animal use
that focuses on changing society through force and fear . Animal rights actors often reject this faction , pointing to violence as a counterproductive tactic
that invites repression ( e.g.
</item 5>

<item 6>
Animal rights movement
Open rescues tend to be carried out by committed individuals willing to go to jail if prosecuted , but so far no farmer has been willing to press charges . Many
of the ideas used by those who engage in direct action were developed by British activists . Targeting researchers ( edit ) Activists have targeted individual
researchers and have shown up at homes in the middle of the night , threatening their families and children . Overwhelmingly , though , the animal rights
movement is peaceful , and instances of violence have been used in efforts to try to tarnish the entire movement . Criminalization of direct action methods (
edit ) The U.S. Justice Department labels underground groups the Animal Liberation Front and the Earth Liberation Front as terrorist organizations . A November
13 , 2003 edition of CBS News ' 60 Minutes charged that `` eco-terrorists , '' a term used by the United States government to refer to the Animal Liberation
Front and Earth Liberation Front , are considered by the FBI to be `` the country 's biggest domestic terrorist threat . ''
</item 6>

<item 7>
Animal rights movement
John Lewis , a Deputy Assistant Director for Counterterrorism at the FBI , stated in a 60 Minutes interview that these groups `` have caused over $100 million
worth of damage nationwide '' , and that `` there are more than 150 investigations of eco-terrorist crimes underway '' . `` Animal Enterprise Terrorism Act '' ,
the legislation which allows federal authorities to `` help prevent , better investigate , and prosecute individuals who seek to halt biomedical research
through acts of intimidation , harassment , and violence '' was adopted in the USA in 2006 . It has also been described as having ' a chilling effect ' on free
speech . Inter-movement activity ( edit ) Radical animal rights factions address injustices against a variety of groups , therein emphasizing a connection
between discrimination against humans and discrimination against nonhuman animals . An intersectional orientation is seen online , on websites and social media
, and also in offline activity . In Turkey , animal rights groups commonly join other social movements by aligning with online and offline campaigns . In
Istanbul 's 2013 Gezi Park protests , which began as an environmental movement against urban development efforts , various social movement groups participated .
</item 7>

<item 8>
Animal rights movement
They soon developed ( and borrowed ) a range of powerful arguments in support of their views , so that Oxford clinical psychologist Richard Ryder , who was
shortly to become part of the group , writes that `` rarely has a cause been so rationally argued and so intellectually well armed . '' It was a 1965 article by
novelist Brigid Brophy in The Sunday Times which was pivotal in helping to spark the movement . Brophy wrote : `` The relationship of Homo sapiens ( humans ) to
the other animals is one of unremitting exploitation . We employ their work ; we eat and wear them . We exploit them to serve our superstitions : whereas we
used to sacrifice them to our gods and tear out their entrails in order to foresee the future , we now sacrifice them to science , and experiment on their
entrail in the hope -- or on the mere offchance -- that we might thereby see a little more clearly into the present . '' The philosophers found this article and
were inspired by its vigorous unsentimental polemic . At about the same time , Ryder wrote three letters to the Daily Telegraph in response to Brophy 's
arguments .
</item 8>

<item 9>
Animal rights movement
Rolling Stone , December 10 , 2013 . Books Keith Mann , From Dusk ' Til Dawn : An Insiders View of the Growth of the Animal Liberation Movement ( Puppy Pincher
Press 2007 ) . ISBN 978 - 0 - 9555850 - 0 - 5 Ingrid Newkirk , Free the Animals : The Story of the Animal Liberation Front , Lantern Books , 2000 ) . ISBN 1 -
930051 - 22 - 0 Peter Singer , Ethics into Action : Henry Spira and the Animal Rights Movement ( Lanham , MD : Bowman & Littlefield , 1998 ) . ISBN 0 - 8476 -
9073 - 3 Lawrence Finsen and Susan Finsen , The Animal Rights Movement in America : From Compassion to Respect ( New York : Twayne Publishers , 1994 ) . ISBN 0
- 8057 - 3884 - 3 Gary L. Francione , Rain without Thunder : The Ideology of the Animal Rights Movement ( Philadelphia : Temple University Press , 1996 ) .
</item 9>

<item 10>
Animal rights movement
Other books regarded as important include philosopher Tom Regan 's The Case for Animal Rights ( 1983 ) ; Created from Animals : The Moral Implications of
Darwinism by James Rachels ( 1990 ) ; Animals , Property , and the Law ( 1995 ) by legal scholar Gary Francione , Rattling the Cage : Toward Legal Rights for
Animals by another legal scholar Steven M. Wise ( 2000 ) ; and Animal Rights and Moral Philosophy by Julian H. Franklin ( 2005 ) . Gender , class , and other
factors ( edit ) The movement predominately comprises upper - class and middle - class white female members , owing this to its associations with the Victorian
English animal protection movement and American feminism and environmentalism movements . As such , the movement is widely associated in public spheres with
women , femininity , and effeminacy . Public perception of the movement is influenced by gendered evaluations ; movement outsiders tend to view activists as
irrational by virtue of overly emotional sentiments . Aware of this , activists have strategically incorporated men into positions of leadership and theory
production , in order to legitimate the movement and counter popular beliefs about the primacy of emotion in the animal rights movement .
</item 10>

<item 11>
Animal rights movement
.. Issues Ahimsa Anarchism Animal cognition Animal consciousness Animal law Animal model Animal rights and the Holocaust Animal product Animal rights movement
Animal testing Animal testing on non-human primates Animals in sport Anthrozoology Anti-hunting Bile bear Bioethics Blood sport Cambridge Declaration on
Consciousness Carnism Cosmetics testing Chick culling Christianity and animal rights Concentrated Animal Feeding Operation Cormorant culling Covance Cruelty to
animals Deep ecology Ethics of eating meat Fox hunting Fur trade Great ape research ban Green Scare Huntingdon Life Sciences Intensive animal farming Ivory
trade Livestock Meat paradox Nafovanny Nonviolence Open rescue Operation Backfire Pain in animals Pain and suffering in laboratory animals Primate trade Seal
hunting Slaughterhouse Stock - free agriculture Toxicology testing Veganism Vegetarianism Western Australian shark cull more ... Cases Brown Dog affair
Cambridge University primates McLibel case Pit of despair Silver Spring monkeys University of California Riverside 1985 laboratory raid Unnecessary Fuss
Advocates Academics and writers Carol Adams Tom Beauchamp Marc Bekoff Paola Cavalieri Stephen R.L. Clark Alasdair Cochrane J.M.
</item 11>

<item 12>
Animal rights movement
ISBN 1 - 56639 - 461 - 9 Harold D. Guither , Animal Rights : History and Scope of a Radical Social Movement ( Carbondale : Southern Illinois University Press ,
1998 ) . ISBN 0 - 8093 - 2199 - 8 James M. Jasper and Dorothy Nelkin , The Animal Rights Crusade : The Growth of a Moral Protest ( New York : The Free Press ,
1992 ) . ISBN 0 - 02 - 916195 - 9 ( hide ) Animal rights Topics Overview Abolitionism Animal protectionism Animal welfare Speciesism Vegaphobia Veganism more
...
</item 12>

<item 13>
Animal rights movement
Jump up ^ Godlovitch R , Godlovitch S , and Harris J. ( 1972 ) . Animals , Men and Morals : An Inquiry into the Maltreatment of Non-humans ^ Jump up to : ``
Animal Rights : The Modern Animal Rights Movement . '' Encyclopædia Britannica. 2007 . ^ Jump up to : Einwohner , Rachel L. ( February 1999 ) . `` Gender ,
class , and social movement outcomes : Identity and effectiveness in two animal rights campaigns '' . Gender & Society . 13 ( 1 ) : 56 -- 76 . ^ Jump up to :
Groves , Julian McAllister ( 2008 - 06 - 28 ) . `` Learning to Feel : The Neglected Sociology of Social Movements '' . The Sociological Review . 43 ( 3 ) : 435
-- 461 . doi : 10.1111 / j. 1467 - 954x. 1995. tb00610. x . ^ Jump up to : Jonsson , Patrik .
</item 13>

<item 14>
Animal rights movement
An inclusive movement with strong group solidarity would decrease opportunity costs associated with participating ( e.g. , social stigmatization , lack of
alternatives , legal persecution ) and thus serve to increase and sustain participation in the movement . Current status of the movement ( edit ) The movement
is no longer viewed as hovering on the fringe . In the 1980s and 1990s , it was joined by a wide variety of academics and professionals , including lawyers ,
physicians , psychologists , veterinarians , and former vivisectionists , and is now a common subject of study in philosophy departments in Europe and North
America . Animal law courses are taught in 92 out of 180 law schools in the U.S. , and the movement has gained the support of senior legal scholars , including
Alan Dershowitz and Laurence Tribe of Harvard Law School . Chapters of animal rights law have been created in several state bar associations , and resolutions
related to animal rights are regularly proposed within the American Bar Association . In the 1980s , the movement became associated with punk subculture and
ideologies , particularly straight edge hardcore punk in the United States and anarcho - punk in the United Kingdom .
</item 14>

<item 15>
Animal rights movement
Other early influences include : Upton Sinclair 's 1906 novel The Jungle , which drew attention to obscured slaughterhouse operations ; Henry Salt 's treatises
on nonhuman animal rights ; which drew from human abolitionist arguments for recognizing personhood of people considered to be property ; and the Alcott House
of New England , a community serving as a stop on the Underground Railroad and requiring its residents to eat a vegan diet . Philosopher Peter Singer The
contemporary movement is regarded as having been founded in the UK in the early 1970s by a group of Oxford university post-graduate philosophy students , now
known as the `` Oxford Group '' . The group was led by Rosalind and Stanley Godlovitch , graduate students of philosophy who had recently become vegetarians .
The Godlovitches met John Harris and David Wood , also philosophy graduates , who were soon persuaded of the arguments in favour of animal rights and themselves
became vegetarian . The group began to actively raise the issue with pre-eminent Oxford moral philosophers , including Professor Richard Hare , both personally
and in lectures . Their approach was based not on sentimentality ( `` kindness to dumb animals ' ) , but on the moral rights of animals .
</item 15>

<item 16>
Animal rights movement
The use of Internet has allowed the animal rights movement to spread transnationally . For example , the Istanbul Animal Rights Movement 's theory and
repertoires of contention draw from those of various countries that have spread through the use of Internet . The Internet is also used by activists to build
community and avoid stigmatization , and may be a preferred means of activism for marginalized members , such as individuals who are fat . In 2001 , Stop
Huntingdon Animal Cruelty ( SHAC ) , an animal rights group founded in the UK with the aim of ending vivisection practices by Huntingdon Life Sciences ( HLS ) ,
published the names of targets associated with HLS on its website , situating the campaign against HLS in a globally accessible central information source that
allowed for increased support and participation by decreasing opportunity cost . SHAC.net listed targets for `` naming and shaming , '' emphasized and sent
email action alerts , and facilitated written and digital communication between activists and targets . When the UK government later prevented SHAC from
publishing reports from the ALF on its website , an activist created the Bite Back website , which was registered in the US and thus allowed the ALF to publish
reports without reprisal .
</item 16>

<item 17>
Animal rights movement
This association continues on into the 21st century , as evidenced by the prominence of vegan punk events such as Fluff Fest in Europe . Michael Socarras of
Greenberg Traurig told the Association of American Medical Colleges : `` There is a very important shift under way in the manner in which many people in law
schools and in the legal profession think about animals . This shift has not yet reached popular opinion . However , in ( the U.S. ) , social change has and can
occur through the courts , which in many instances do not operate as democratic institutions . Therefore , the evolution in elite legal opinion is extremely
significant ... '' Philosophical and legal aims ( edit ) Further information : Main animal rights philosophical approaches and Veganarchism The movement aims to
include animals in the moral community by putting the basic interests of non-human animals on an equal footing with the basic interests of human beings . A
basic interest would be , for example , not being made to suffer pain on behalf of other individual human or non-human animals . The aim is to remove animals
from the sphere of property and to award them personhood ; that is , to see them awarded legal rights to protect their basic interests .
</item 17>

<item 18>
Animal rights movement
Contents ( hide ) 1 Terms and factions 2 History 3 Gender , class , and other factors 4 Current status of the movement 5 Philosophical and legal aims 6 Legal
changes influenced by the movement 7 Strategy and tactical repertoires 7.1 Use of new information communication technologies ( ICTs ) 7.2 Undercover
surveillance 7.3 Boycott 7.4 Moral shocks 7.5 Direct action 7.6 Targeting researchers 8 Criminalization of direct action methods 9 Inter-movement activity 10
Countermovement 11 Notes 12 Further reading Terms and factions ( edit ) All animal liberationists believe that the individual interests of non-human animals
deserve recognition and protection , but the movement can be split into two broad camps . Animal rights advocates , or rights liberationists , believe that
these basic interests confer moral rights of some kind on the animals , and / or ought to confer legal rights on them ; see , for example , the work of Tom
Regan .
</item 18>

<item 19>
Animal rights movement
x . ^ Jump up to : Jonsson , Patrik . `` Tracing an animal - rights philosophy '' , Christian Science Monitor , October 9 , 2001 . Jump up ^ `` Animal law
courses '' Archived March 6 , 2008 , at the Wayback Machine. , Animal Legal Defense Fund . Jump up ^ Dershowitz , Alan . Rights from Wrongs : A Secular Theory
of the Origins of Rights , 2004 , pp. 198 -- 99 , and `` Darwin , Meet Dershowitz , '' The Animals ' Advocate , Winter 2002 , volume 21 . Jump up ^ Smith ,
Wesley J. A Rat Is a Pig Is a Dog Is a Boy : The Human Cost of the Animal Rights Movement , Encounter Books , 2009 , p. 68 ^ Jump up to : `` ' Personhood '
Redefined : Animal Rights Strategy Gets at the Essence of Being Human '' Archived October 19 , 2003 , at the Wayback Machine. , Association of American Medical
Colleges . Retrieved July 12 , 2006 .
</item 19>

<item 20>
Animal rights movement
, the Animal Enterprise Terrorism Act ) and does not economically or politically challenge extant systems . Smaller factions include groups focused around faith
- based animal rights theory and veganarchists , whose approach is characterized by a critique of capitalism on the grounds that it has led to mass nonhuman ,
human , and environmental exploitation . Such factionalizing , researchers have pointed out , is common to social movements and plays a role in sustaining their
health . History ( edit ) Further information : 20th century : Increase in animal use ; animal rights movement , Gary Francione , Tom Regan , Richard D. Ryder ,
and Peter Singer The Animal Rights Movement traces back to the animal protection movement in Victorian England , which was initiated by aristocratic moral
crusaders in response to the poor treatment of urban workhorses and stray dogs .
</item 20>
=== END ITEM id=577ede723f136aac ===
