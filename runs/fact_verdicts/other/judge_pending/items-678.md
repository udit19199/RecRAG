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

=== ITEM id=638e78039e5691d4 ===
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
- 82.82500 Retrieved from `` https://en.wikipedia.org/w/index.php?title=Battle_of_Lake_Erie&oldid=799568331 '' Categories : Conflicts in 1813 Battles involving
Canada History of Ohio Naval battles of the War of 1812 Naval battles involving Canada Lake Erie 1813 in Ohio September 1813 events Hidden categories : CS1
maint : Extra text : authors list Pages using deprecated image syntax Articles needing additional references from September 2017 All articles needing additional
references Wikipedia articles incorporating a citation from The American Cyclopaedia Wikipedia articles incorporating a citation from The American Cyclopaedia
with a Wikisource reference Coordinates not on Wikidata Use dmy dates from May 2011 Talk Contents About Wikipedia Afrikaans Català Deutsch Español Français 한국어
Magyar Bahasa Melayu 日本 語 Polski Português ไทย 中文 Edit links This page was last edited on 8 September 2017 , at 14 : 22 . Text is available under the Creative
Commons Attribution - ShareAlike License ; additional terms may apply .
</item 1>

<item 2>
Battle of Lake Erie
Fort Bowyer Action of 13 December 1814 Lake Borgne New Orleans Fort St. Philip 2nd Fort Bowyer Pacific Ocean James Island Charles Island Nuku Hiva Downes
Expedition Porter Expedition Typee Valley Valparaiso ( Capture of USS Essex ) Seringapatam Mutiny Action of 9 May 1814 The Battle of Lake Erie , sometimes
called the Battle of Put - in - Bay , was fought on 10 September 1813 , in Lake Erie off the coast of Ohio during the War of 1812 . Nine vessels of the United
States Navy defeated and captured six vessels of the British Royal Navy . This ensured American control of the lake for the rest of the war , which in turn
allowed the Americans to recover Detroit and win the Battle of the Thames to break the Indian confederation of Tecumseh . It was one of the biggest naval
battles of the War of 1812 .
</item 2>

<item 3>
Battle of Lake Erie
Also present at Black Rock were the schooners Somers and Ohio and the sloop - rigged Trippe , which had all been purchased by the United States Navy and were
being converted into gunboats . While the British held Fort Erie and the nearby batteries which dominated the Niagara River , all these vessels were pinned down
and unable to leave Black Rock . Late in 1812 , Paul Hamilton , the United States Secretary of the Navy had received long - time American lake mariner Daniel
Dobbins , who had escaped capture at Detroit and brought information on the British forces on Lake Erie . Dobbins recommended the bay of Presque Isle in Erie ,
Pennsylvania as a naval base on the lake . ( `` Presqu'isle '' is French for `` peninsula '' , literally `` almost an island '' ) . Dobbins was dispatched to
build four gunboats there , although Lieutenant Elliot objected to the lack of facilities . Commodore Isaac Chauncey had been appointed to command of the United
States naval forces on the Great Lakes in September 1812 .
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
James Massacre Missouri Battle of Credit Island Battle of the Sink Hole British North America Lower Canada Battle of the Chateauguay First Battle of Lacolle
Mills Second Battle of Lacolle Mills Upper Canada Battle of Beaver Dams Battle of Chippawa Battle of Cook 's Mills Battle of Crysler 's Farm Battle of Fort
George Battle of Frenchman 's Creek Battle of Longwoods Battle of Lundy 's Lane Battle of Malcolm 's Mills Battle of Queenston Heights Battle of Stoney Creek
Battle of the Thames Battle of York Capture of Fort Erie Raid on Elizabethtown Raid on Port Dover Raid on Gananoque Siege of Fort Erie Spanish Empire Spanish
Florida Battle of Pensacola Naval battles Atlantic Ocean Capture of HMS Boxer Capture of HMS Cyane Capture of HMS Epervier Capture of HMS Frolic Capture of HMS
Penguin Capture of HMS Dominica Capture of USS Argus Capture of USS Chesapeake Capture of USS President Chesapeake Bay Flotilla USS Constitution vs HMS Java
Sinking of HMS Avon Battle of Fayal Sinking of HMS Peacock Sinking of HMS Reindeer USS Constitution vs HMS Guerriere USS United States vs HMS Macedonian
Caribbean Sea Battle of La Guaira Great Lakes Battle of Lake Erie
</item 5>

<item 6>
Battle of Lake Erie
Niagara broke through the British line ahead of Detroit and Queen Charlotte and luffed up to fire raking broadsides from ahead of them , while Caledonia and the
American gunboats fired from astern . Although the crews of Detroit and Queen Charlotte managed to untangle the two ships they could no longer offer any
effective resistance . Both ships surrendered at about 3 : 00 pm . The smaller British vessels tried to flee but were overtaken and also surrendered . Although
Perry won the battle on Niagara , he received the British surrender on the deck of the recaptured Lawrence to allow the British to see the terrible price his
men had paid . Casualties ( edit ) The British lost 41 killed and 94 wounded . The surviving crews , including the wounded , numbered 306 . Captain Barclay ,
who had previously lost his left arm in 1809 , lost a leg and part of his thigh in the action while his remaining arm was rendered `` permanently motionless ''
. The Americans lost 27 killed and 96 wounded , of whom 2 later died .
</item 6>

<item 7>
Battle of Lake Erie
( Four were destroyed when the British captured Black Rock , where they were laid up , following the Battle of Buffalo at the end of 1813 , and four were
boarded and captured in separate incidents on Lake Erie and Lake Huron . ) After the war , there was a bitter quarrel between Perry and Elliot over their
respective parts in the action , mostly fought at second hand in the press . On the British side , Barclay was exonerated of any blame by a court - martial but
was too badly injured to see service again for several years . Reconstructions and memorials ( edit ) In 1820 Lawrence and Niagara were intentionally sunk near
Misery Bay in Lake Erie , as they had `` went to rot . '' In 1875 , Lawrence was raised and moved to Philadelphia , where she was displayed at the 1876
Centennial Exposition . Later that year , the ship burned when the pavilion that housed it caught fire . Although Niagara was raised and restored in 1913 , she
subsequently fell into disrepair . She was eventually disassembled , and portions of her were used in a reconstructed Niagara , which is now on view in Erie ,
Pennsylvania .
</item 7>

<item 8>
Battle of Lake Erie
The commander of the British troops on the Detroit frontier , Major - General Henry Procter , was similarly starved of soldiers and munitions by his superiors .
He declined to make an attack on Presque Isle unless he was reinforced , and instead he incurred heavy losses in an unsuccessful attack on Fort Stephenson ,
which he mounted at the urgings of some of his Indian warriors . Blockades of Presque Isle and Amherstburg ( edit ) By mid-July , the American squadron was
almost complete , although not yet fully manned ( Perry claimed to have only 120 men fit for duty ) . The British squadron maintained a blockade of Presque Isle
for ten days from 20 July to 29 July . The harbour had a sandbar across its mouth , with only 5 feet ( 1.5 m ) of water over it , which prevented Barclay
sailing in to attack the American ships ( although Barclay briefly skirmished with the defending batteries on 21 July ) , but also prevented the Americans
leaving in fighting order . Barclay had to lift the blockade on 29 July because of shortage of supplies and bad weather .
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

<item 11>
Battle of Lake Erie
External links ( edit ) Wikimedia Commons has media related to Battle of Lake Erie . United States Navy portal Rhode Island portal Erie portal Ohio portal War
of 1812 portal History of Canada portal Wikiquote has quotations related to : Battle of Lake Erie `` Log of the Battle of Lake Erie '' by Sailing Master William
Taylor US Brig Niagara Barclay 's court martial records and correspondence Battle of Lake Erie Historical Sources Animated history of the Battle of Lake Erie ``
Erie , Lake , Battle of '' . The American Cyclopædia. 1879 . Conflicts of the War of 1812 Battles of the War of 1812 United States Washington , D.C. Burning of
Washington Georgia Battle of Fort Peter Louisiana Battle of New Orleans Siege of Fort St. Philip Maryland Battle of Baltimore Battle of Bladensburg Battle of
Caulk 's Field Battle of North Point Battle of St.
</item 11>

<item 12>
Battle of Lake Erie
The Americans lost 27 killed and 96 wounded , of whom 2 later died . Of the vessels involved , the three most battered ( the American brig Lawrence and the
British ships Detroit and Queen Charlotte ) were converted into hospital ships . A gale swept the lake on 13 September and dismasted Detroit and Queen Charlotte
, further shattering the already battered ships . Once the wounded had been ferried to Erie , Lawrence was restored to service for 1814 , but the two British
ships were effectively reduced to hulks . Aftermath ( edit ) This section needs additional citations for verification . Please help improve this article by
adding citations to reliable sources . Unsourced material may be challenged and removed . ( September 2017 ) ( Learn how and when to remove this template
message ) Perry 's vessels and prizes were anchored and hasty repairs were underway near West Sister Island when Perry composed his now famous message to
Harrison . Scrawled in pencil on the back of an old envelope , Perry wrote : Dear General : We have met the enemy and they are ours . Two ships , two brigs ,
one schooner and one sloop .
</item 12>

<item 13>
Battle of Lake Erie
144 - 145 . Vessels ' commanders from the same source , p. 146 Notes ( edit ) Jump up ^ Copes 1994 , p. 63 . ^ Jump up to : Roosevelt 2004 , pp. 260 -- 261 .
Jump up ^ Elliott to Hamiliton , Oct. 9th , 1812 in Dudley ( ed . ) , William S . The Naval War of 1812 : A Documentary History . 1 . pp. 327 -- 331 . CS1 maint
: Extra text : authors list ( link ) ^ Jump up to : Roosevelt 2004 , p. 141 . ^ Jump up to : Elting 1995 , p. 90 . Jump up ^ Malcomson 1998 , p. 74 . Jump up ^
Forester 2005 , p. 136 . Jump up ^ Forester 2005 , p. 143 . Jump up ^ Forester 2005 , p. 137 . Jump up ^ Hitsman 1999 , p. 166 .
</item 13>

<item 14>
Battle of Lake Erie
Nevertheless , the Americans lacked any counter to the British armed vessels . The only American warship on Lake Erie , the brig Adams , was not ready for
service at the start of the war , and when the American army of Brigadier General William Hull abandoned its invasion of Canada , Adams was pinned down in
Detroit by the British batteries at Sandwich on the Canadian side of the Detroit River . The British Major - General Isaac Brock used his control of the lake to
defeat Hull 's army at the Siege of Detroit , by cutting the American supply lines and rapidly transferring himself and some reinforcements to Amherstburg from
where they launched a successful landing on the American side of the Detroit River . The British took Adams when Detroit was surrendered , renaming her Detroit
. Together with the brig Caledonia , which had been commandeered from the Canadian North West Company , she was boarded and captured near Fort Erie on 9 October
, by American sailors and soldiers led by Lieutenant Jesse Elliot . Detroit ran aground on an island in the middle of the Niagara River and was set on fire to
prevent her being recaptured . Caledonia was taken to the navy yard at Black Rock and commissioned into the United States Navy .
</item 14>

<item 15>
Battle of Lake Erie
Battle of Lake Erie - wikipedia Battle of Lake Erie Jump to : navigation , search Battle of Lake Erie Part of the War of 1812 Battle of Lake Erie by William
Henry Powell , painted 1865 , shows Oliver Hazard Perry transferring from Lawrence to Niagara Date 10 September 1813 Location Lake Erie , near Put - in - Bay ,
Ohio Result Decisive American victory Belligerents United States United Kingdom Commanders and leaders Oliver Hazard Perry Jesse Elliot Robert Heriot Barclay
Robert Finnis Strength 5 schooners 3 brigs 1 sloop 2 ships 1 brig 2 schooners 1 sloop Casualties and losses 27 killed 96 wounded 1 brig severely damaged 41
killed 93 wounded 306 captured entire squadron captured Detroit frontier Tippecanoe Fort Mackinac ( 1812 ) Brownstown Maguaga Fort Dearborn Detroit Fort
Harrison Fort Wayne Wild Cat Creek Mississinewa Frenchtown Africa Point Fort Meigs Fort Stephenson Lake Erie Thames Longwoods Prairie du Chien Campbell Island
Mackinac Island ( 1814 ) Lake Huron Malcolm 's Mills Naval campaigns of the War of 1812 Atlantic Ocean USS Essex vs HMS Alert USS Constitution vs HMS
</item 15>

<item 16>
Battle of Lake Erie
He made one brief visit to Erie on 1 January 1813 where he approved Dobbins 's actions and recommended collecting materials for a larger vessel , but then
returned to Lake Ontario where he afterwards concentrated his energies . 1813 ( edit ) In January 1813 , William Jones ( who had replaced Hamilton as the United
States Secretary of the Navy ) ordered the construction of two brig - rigged corvettes at Presque Isle , and transferred shipwright Noah Brown there from
Sackets Harbor on Lake Ontario to take charge of construction . Other than their rig and crude construction ( such as using wooden pegs instead of nails because
of shortages of the latter ) , the two brigs were close copies of the contemporary USS Hornet . The heaviest armament for the ships came from foundries on
Chesapeake Bay , and were moved to Presque Isle only with great difficulty . ( The Americans were fortunate in that some of their largest cannon had been
dispatched shortly before raiding parties under Rear - Admiral George Cockburn destroyed a foundry at Frenchtown on the eastern seaboard . )
</item 16>

<item 17>
Battle of Lake Erie
Naval campaigns of the War of 1812 Atlantic Ocean USS Essex vs HMS Alert USS Constitution vs HMS Guerriere Capture of HMS Frolic USS United States vs HMS
Macedonian USS Constitution vs HMS Java Sinking of HMS Peacock Rappahannock River Capture of USS Chesapeake Capture of HMS Dominica Capture of USS Argus Capture
of HMS Boxer Capture of USS Frolic Capture of HMS Epervier Sinking of HMS Reindeer Sinking of HMS Avon Fayal Capture of USS President Capture of HMS Cyane and
HMS Levant Capture of HMS Penguin Capture of East India Company ship Nautilus East Coast Chesapeake Bay Alexandria Baltimore Hampden Fort Peter Great Lakes /
Saint Lawrence River Lake Ontario 1st Sacket 's Harbor York Fort George 2nd Sacket 's Harbor Lake Erie Fort Oswego Lake Huron Lake Champlain West Indies / Gulf
Coast La Guaira 1st Fort Bowyer Action of 13 December 1814 Lake Borgne New Orleans Fort St.
</item 17>

<item 18>
Battle of Lake Erie
It was one of the biggest naval battles of the War of 1812 . Contents ( hide ) 1 Background 1.1 1812 1.2 1813 1.3 Blockades of Presque Isle and Amherstburg 2
Battle 3 Casualties 4 Aftermath 5 Reconstructions and memorials 6 Reasons for the American victory 7 Order of battle 8 Footnotes 9 Notes 10 References 11
Further reading 12 External links Background ( edit ) 1812 ( edit ) When the war broke out , the British immediately seized control of Lake Erie . They already
had a small force of warships there : the sloop - of - war Queen Charlotte and the brig General Hunter . The schooner Lady Prevost was under construction and
was put into service a few weeks after the outbreak of war . These vessels were controlled by the Provincial Marine , which was a military transport service and
not a naval service . Nevertheless , the Americans lacked any counter to the British armed vessels .
</item 18>

<item 19>
Battle of Lake Erie
ISBN 0 - 8117 - 2876 - 5 . Roosevelt , Theodore ( 2004 ) . The Naval War of 1812 . New York : The Modern Library . ISBN 0 - 375 - 75419 - 9 . Skaggs , David ;
Atloff , Gerard ( 1997 ) . A Signal Victory : The Lake Erie Campaign , 1812 -- 13 . Naval Institute Press . ISBN 1 - 55750 - 892 - 5 . Symonds , Craig ( 2005 )
. Decision at Sea . Oxford University Press . ISBN 0 - 19 - 517145 - 4 . Zaslow , Morris ( ed ) . ( 1964 ) . The Defended Border : Upper Canada and the War of
1812 . Toronto : Macmillan of Canada . ISBN 0 - 7705 - 1242 - 9 . Further reading ( edit ) Axelrod , Alen ; Phillips , Charles . The MacMillan Dictionary of
Military Biography ( New York : MacMillan , 1998 . )
</item 19>

<item 20>
Battle of Lake Erie
The British army under Procter had made preparations to abandon its positions even before Procter knew the result of the battle . In spite of exhortations from
Tecumseh , who led the confederation of Indian tribes allied to Britain , Procter had already abandoned Amherstburg and Detroit and began to retreat up the
Thames River on 27 September . Lacking supplies , Tecumseh 's Indians had no option but to accompany him . Harrison caught up with Procter 's retreating force
and defeated them on 5 October at the Battle of the Thames , where Tecumseh was killed , as was his second - in command and most experienced warrior , Wyandot
Chief Roundhead . The victory on Lake Erie had disproportionate strategic import . The Americans controlled Lake Erie for the remainder of the war . This
accounted for much of the Americans ' successes on the Niagara peninsula in 1814 and also removed the threat of a British attack on Ohio , Pennsylvania , or
Western New York . However , an expedition in 1814 to recover Mackinac Island on Lake Huron failed , and the Americans lost eight of their smaller vessels and
prizes .
</item 20>
=== END ITEM id=638e78039e5691d4 ===

=== ITEM id=ac0384b69718f1c4 ===
Gold sentences and facts:
Sentence 0:  The film stars Juno Temple, Julia Garner, Alessandro Nivola, Maggie Siff, Olivia Luccardi and Philip Ettinger.
  Fact 0.0: The film stars Juno Temple.
  Fact 0.1: The film stars Julia Garner.
  Fact 0.2: The film stars Alessandro Nivola.
  Fact 0.3: The film stars Maggie Siff.
  Fact 0.4: The film stars Olivia Luccardi.
  Fact 0.5: The film stars Philip Ettinger.
Sentence 1:  She has appeared in films such as " Black Mass", "The Other Boleyn Girl", "Wild Child", "Atonement", "Maleficent", "The Three Musketeers" and "The Dark Knight Rises".
  Fact 1.0: The actress has appeared in the film Black Mass.
  Fact 1.1: The actress has appeared in the film The Other Boleyn Girl.
  Fact 1.2: The actress has appeared in the film Wild Child.
  Fact 1.3: The actress has appeared in the film Atonement.
  Fact 1.4: The actress has appeared in the film Maleficent.
  Fact 1.5: The actress has appeared in the film The Three Musketeers.
  Fact 1.6: The actress has appeared in the film The Dark Knight Rises.

Retrieved items:
<item 1>
Kate Winslet filmography
Kate Winslet is a British actress and singer who has appeared in numerous films and television series.

 Her film debut was as Juliet Hulme in the 1994 film "Heavenly Creatures".

 She went on to appear in the later 1990s films "Sense and Sensibility" as Marianne Dashwood (1995), which earned her a nomination for the Academy Award for
Best Supporting Actress, "Jude" as Sue Bridehead (1996), "Hamlet" as Ophelia (1996) and "Titanic" as Rose DeWitt Bukater (1997).

 For her role in "Titanic", it earned her Best Actress nominations for an Academy Award, Golden Globe and Screen Actors Guild Award.
</item 1>

<item 2>
Juliet Weber
Juliet Weber is a producer, director, writer, and an editor for the film industry.

 She co-produced films such as Fastpitch (2000) and Unchained Memories (2003).
</item 2>

<item 3>
Wonder Wheel (film)
Wonder Wheel is an upcoming American drama film written and directed by Woody Allen.

 It stars Jim Belushi, Juno Temple, Justin Timberlake and Kate Winslet.

 The film is set in a late 1950s amusement park at Coney Island.
</item 3>

<item 4>
Cracks (film)
Cracks is a 2009 independent drama psychological thriller film starring Eva Green, James McGovern, Juno Temple, María Valverde, and Imogen Poots, which was
released theatrically in the UK and Ireland on 4 December 2009.

 In the United States it was released by IFC Films on 18 March 2011, and premiered on Showtime in late 2011.
</item 4>

<item 5>
Girl 6
Girl 6 is a 1996 American comedy-drama film by director Spike Lee about a phone sex operator.

 Theresa Randle played the title character, and playwright Suzan-Lori Parks wrote the screenplay.

 The soundtrack is composed entirely of songs written by Prince.

 The film was screened in the Un Certain Regard section at the 1996 Cannes Film Festival.

 Directors Quentin Tarantino and Ron Silver make cameo appearances as film directors at a pair of interesting auditions.

 It is the first film directed by Lee in which he did not write the screenplay.
</item 5>

<item 6>
The Doom Generation
The Doom Generation is a 1995 American dark comedy film written and directed by Gregg Araki.

 It stars James Duval, Rose McGowan, and Johnathon Schaech.

 The film follows two troubled teenage lovers Amy Blue (McGowan) and Jordan White (Duval) who pick up a young handsome drifter named Xavier Red (Schaech).

 After he accidentally kills a store's clerk, the trio embarks on a journey full of sex, violence, and people from Amy's past.

 Billed as "A Heterosexual Movie by Gregg Araki", "The Doom Generation" is the second film in the director's trilogy known as the "Teenage Apocalypse Trilogy",
the first being "Totally Fucked Up" (1993) and the last one "Nowhere" (1997).

 The characters of Amy Blue and Jordan White are based on the Mark Beyer comic strip "Amy and Jordan".
</item 6>

<item 7>
Dirty Girl (2010 film)
Dirty Girl is a 2010 American coming of age comedy-drama film written and directed by Abe Sylvia.

 It stars Juno Temple, Milla Jovovich and William H. Macy.

 It premiered at the 2010 Toronto International Film Festival on September 12, 2010.

 It was distributed theatrically by The Weinstein Company on October 7, 2011.
</item 7>

<item 8>
Small Apartments
Small Apartments is a 2012 American comedy film directed by Jonas Åkerlund.

 It tells the story of Franklin Franklin, played by Matt Lucas, who by mistake kills his landlord, Mr. Olivetti, played by Peter Stormare.

 The cast co-stars Dolph Lundgren, Johnny Knoxville, James Caan, Billy Crystal, Juno Temple, Rebel Wilson, Saffron Burrows and Amanda Plummer.

 The screenplay was written by Chris Millis and adapted from his own novella.

 The film premiered at the South by Southwest Film Festival on March 10, 2012.
</item 8>

<item 9>
Cher filmography
Throughout her acting career, Cher has mainly in comedy, drama, and romance films.

 She has appeared in thirteen films, including two as a cameo.

 She has also appeared in one starring theater role, numerous television commercials and directed a piece of the motion picture "If These Walls Could Talk" in
1996 and some of her music videos of the Geffen-era in late 1980s and in early 1990s.

 Cher has starred in various international television commercials, as well as high-profile print advertising for Lori Davis (1992).

 Before she started her film career, she had a couple of hits in the 1960s, as a solo artist, and with her ex-husband Sonny Bono as the couple Sonny & Cher.
</item 9>

<item 10>
Lovelace (film)
Lovelace is a 2013 American biographical drama film about porn actress Linda Boreman, better known as Linda Lovelace, star of "Deep Throat", a seminal 1972 film
at the forefront of the Golden Age of Porn.

 "Lovelace" covers her life from age 20 to 32.

 Directed by Rob Epstein and Jeffrey Friedman, the film was written by Andy Bellin and stars Amanda Seyfried, Peter Sarsgaard, Sharon Stone, Adam Brody, James
Franco, Chloë Sevigny, and Juno Temple.

 The film had its world premiere on January 22, 2013, at the 2013 Sundance Film Festival and opened in a U.S. limited release on August 9, 2013.
</item 10>

<item 11>
Juno Temple
Juno Temple (born 21 July 1989) is an English actress.

 She has appeared in films such as " Black Mass", "The Other Boleyn Girl", "Wild Child", "Atonement", "Maleficent", "The Three Musketeers" and "The Dark Knight
Rises".

 She also had a starring role in the HBO period drama series "Vinyl".
</item 11>

<item 12>
One Percent More Humid
One Percent More Humid is a 2017 American drama film written and directed by Liz W. Garcia.

 The film stars Juno Temple, Julia Garner, Alessandro Nivola, Maggie Siff, Olivia Luccardi and Philip Ettinger.
</item 12>

<item 13>
Reese Witherspoon
Laura Jeanne Reese Witherspoon ( ; born March 22, 1976) is an American actress, producer, and entrepreneur.

 Born in New Orleans and raised in Tennessee, she began her career as a child actress, making her professional screen debut in "The Man in the Moon" (1991), for
which she was nominated for a Young Artist Award.

 Following breakout roles in "" (1992) and "Jack the Bear" (1993), she starred in the comedy-drama "Pleasantville" (1998), for which she won the Young Hollywood
Award for Breakthrough Performance.

 Her leading role of Tracy Flick in "Election" (1999) was nominated for a Golden Globe Award.
</item 13>

<item 14>
Magic Magic (2013 film)
Magic Magic is a 2013 American-Chilean psychological thriller film written and directed by Sebastián Silva and starring Juno Temple, Emily Browning, Michael
Cera, and Catalina Sandino Moreno.
</item 14>

<item 15>
Zooey Deschanel filmography
American actress Zooey Deschanel made her film debut in the 1999 comedy feature "Mumford".

 She went on to gained public attention by co-starred in the comedy-drama "Almost Famous" (2000), the independent drama "Manic" (2001), opposite Joseph
Gordon-Levitt, and the comedy-drama "The Good Girl" (2002).

 She landed her first major role as a 18-year-old virgin in the romantic drama "All the Real Girls" (2003), for which she was nominated for an Independent
Spirit Award for Best Female Lead.

 Deschanel's biggest commercial success, as of 2017, came with the Christmas-fantasy film "Elf" (also in 2003), which grossed over $220 million worldwide.
</item 15>

<item 16>
Chloe (film)
Chloe is a 2009 erotic thriller film directed by Atom Egoyan, a remake of the 2003 French film "Nathalie...".

 It stars Julianne Moore, Liam Neeson, and Amanda Seyfried in the title role.

 Its screenplay was written by Erin Cressida Wilson, based on the earlier French film, written by Anne Fontaine.
</item 16>

<item 17>
Heavenly Creatures
Heavenly Creatures is a 1994 New Zealand psychological drama directed by Peter Jackson, from a screenplay he co-wrote with his partner, Fran Walsh, about the
notorious 1954 Parker–Hulme murder case in Christchurch, New Zealand.

 The film features Melanie Lynskey and Kate Winslet in their screen debuts with supporting roles by Sarah Peirse, Diana Kent, Clive Merrison, and Simon
O'Connor.

 The main premise deals with the relationship between two teenage girls, Pauline Parker and Juliet Hulme, who murder Parker's mother.

 The events of the film cover the period from their meeting in 1952 to the murder in 1954.
</item 17>

<item 18>
Rachelle Henry
Rachelle Henry (born December 16, 2000) is an American teen actress and filmmaker.

 She played the role of Sandy Hobbs in the TLC (TV network) Series "Escaping the Prophet"and Lissa Golaski in "Depth", the film prequel to the Soma (video game)
by Frictional Games.

 She is also known for directing and producing short films containing messages of social influence and coming of age themes including "MISSING" and "Almost
Boyfriends".
</item 18>

<item 19>
Deadfall (2012 film)
Deadfall is a 2012 American crime drama film directed by Stefan Ruzowitzky, written by Zach Dean and starring Eric Bana, Olivia Wilde, and Charlie Hunnam.
</item 19>

<item 20>
Jack &amp; Diane (film)
Jack & Diane is a 2012 American romantic horror film written and directed by Bradley Rust Gray, and starring Riley Keough and Juno Temple.

 Olivia Thirlby and Ellen Page were originally cast for the lead roles in 2008 before the project was postponed.
</item 20>
=== END ITEM id=ac0384b69718f1c4 ===

=== ITEM id=cfb0f3a743c95894 ===
Gold sentences and facts:
Sentence 0: The Ming dynasty also engaged in a thriving trade with both Europe and Japan . The amount of silver flowing into the Ming dynasty was estimated by Joseph Needham at 300 million taels , which is equivalent to more than 190 billion dollars in today 's money . In addition to silver , the Ming also imported many European firearms , in order to ensure the modernness of their weapons .
  Fact 0.0: The Ming dynasty engaged in a thriving trade with both Europe and Japan.
  Fact 0.1: Joseph Needham estimated the amount of silver flowing into the Ming dynasty at 300 million taels.
  Fact 0.2: 300 million taels is equivalent to more than 190 billion dollars in today's money.
  Fact 0.3: In addition to silver, the Ming dynasty imported many European firearms.
  Fact 0.4: The Ming dynasty imported European firearms in order to ensure the modernness of their weapons.

Retrieved items:
<item 1>
Economy of the Ming dynasty
A new class of wage laborers sprung up where none had existed before . In Jingde alone , it was reported that there were no less than 300 pottery factories ,
all operated by wage laborers . Early encouragement of agriculture under Hongwu ( edit ) In order to recover from rule of the Mongols and the wars that followed
them , the Hongwu Emperor enacted pro-agricultural policies . The state invested extensively in agricultural canals , reduced taxes on agriculture to 1 / 30 of
the output , and later to 1.5 % of agricultural output . Ming farmers also introduced many innovations such as water - powered plows , and new agricultural
methods such as crop rotation . This led to a massive agricultural surplus that became the basis of a market economy . Emergence of commercial plantations (
edit ) The Ming saw the rise of commercial plantations who produced crops suitable to their regions . Tea , fruits , paint and other goods were produced on a
massive scale by these agricultural plantations . Regional patterns of production established during this period continued into the Qing dynasty . The Columbian
exchange brought crops such as corn with these foreign crops .
</item 1>

<item 2>
Migration in China
Great Leap Forward Four Modernizations Socialist market economy `` Grasping the large , letting go of the small '' Scientific Development Concept Historical GDP
Industries Industry ( history ) Advanced materials Aquaculture Automotive Aviation Aircraft Aerospace Beer Biotechnology Business process outsourcing Cement
Container Cotton Electric motor Electric power Electronics Film Fishing Gambling Hedge fund Internet Media Mining ( Gold mining ) Mobile phone Online gaming
Pearl farming Pharmaceuticals & Pharmacy Publishing & Academic publishing Radio Railway ( Equipment ) Rare earth Real estate Renewable energy Securities Sex
toys Shipping Silk Software Steel Telecommunications Television ( Digital ) Tourism Textiles Video gaming Wine Development Zones Special Economic Zones Suzhou
Industrial Park Dalian Software Park Zhangjiang Hi - Tech Park Metropolitan regions of China Energy Energy policy Coal Oil Oil shale Oil refineries Nuclear
Renewable Wind Solar Geothermal Trade and infrastructure Trade history World Trade Center Transport Communications Postal history Tourism Shipping Illegal drug
trade Hong Kong Trade Development Council Ports Water supply and sanitation Exports Trading partners Law and regulations Tax system Labor contract law Labor
relations Food safety Intellectual property Finance and banking Financial system Financial services Chinese currency Chinese yuan Renminbi China Banknote
Printing and Minting Corporation Banking History Central bank Other banks Foreign exchange reserve Beijing Financial Street Stock Exchange Executive Council
Shanghai Stock Exchange ( SSE Composite Index ) Shenzhen Stock Exchange ( SZSE Component Index )
</item 2>

<item 3>
Migration in China
Besides moving into the Liao area in southern Manchuria , the path linking Jinzhou , Fengtian , Tieling , Changchun , Hulun , and Ningguta was settled by Han
Chinese during the Qianlong Emperor 's reign , and Han Chinese were the majority in urban areas of Manchuria by 1800 . To increase the Imperial Treasury 's
revenue , the Qing sold formerly Manchu only lands along the Sungari to Han Chinese at the beginning of the Daoguang Emperor 's reign , and Han Chinese filled
up most of Manchuria 's towns by the 1840s according to Abbe Huc . Inner Mongolia ( edit ) Han Chinese were officially forbidden to settle in Inner and Outer
Mongolia . Mongols were forbidden from crossing into the Han Chinese 18 provinces ( neidi ) without permission and were given punishments if they did . Mongols
were forbidden from crossing into another Mongol leagues . Han Chinese settlers violated the rule and crossed into and settled in Inner Mongolia .
</item 3>

<item 4>
Economy of the Ming dynasty
These privately made `` sycee '' first came into use in Guangdong , spreading to the lower Yangtze sometime before 1423 , the year it became acceptable for
payment of tax obligations . In the mid-15th century , the paucity of circulating silver caused a monetary contraction and extensive reversion to barter . The
problem was met through smuggled , then legal , importation of Japanese silver ( mostly through the Portuguese and Dutch ) and Spanish silver from Potosí
carried on the Manila galleons . Provincial taxes were required to be paid in silver in 1465 ; the salt tax , in 1475 ; and corvée exemptions , in 1485 . By the
late Ming , the amount of silver being used was extraordinary : at a time when English traders considered tens of thousands of pounds an exceptional fortune ,
the Zheng clan of merchants regularly engaged in transactions valued at millions of taels .
</item 4>

<item 5>
Economy of the Ming dynasty
Many of these markets appeared in the rural countryside , where goods were exchanged and bartered . A second type of market that developed in China was the
urban - rural type , in which rural goods were sold to urban dwellers . This was particular the case when landlords decided to reside in the cities , and use
income coming from rural land holding to facilitate exchange in the cities . Another way this type of market was used was professional merchants who bought
rural goods in large quantities . The third type of market was the `` national market '' which was developed during the Song dynasty but particularly enhanced
during the Ming . This market involved not only the exchange described above , but also products produced directly for the market . Unlike earlier dynasties ,
many Ming peasants were no longer producing only products they needed ; many of them produced products for the market , which then they sold at a profit . Trade
and investment ( edit ) Main article : Haijin In the early Ming , after the devastation of the war which expelled the Mongols , the Hongwu Emperor imposed
severe restrictions on trade ( the `` haijin '' ) .
</item 5>

<item 6>
Economy of the Ming dynasty
Economy of the Ming dynasty - wikipedia Economy of the Ming dynasty Jump to : navigation , search This article needs additional citations for verification .
Please help improve this article by adding citations to reliable sources . Unsourced material may be challenged and removed . ( October 2010 ) ( Learn how and
when to remove this template message ) The Ming Empire around 1580 The economy of the Ming dynasty ( 1368 -- 1644 ) of China was the largest in the world during
that period . It is regarded as one of China 's three golden ages ( the other two being the Han and Song periods ) . The period was marked by the increasing
political influence of the merchants , the gradual weakening of imperial rule , and technological advances .
</item 6>

<item 7>
Economy of the Ming dynasty
Ming tombs Imperial Tombs of the Ming and Qing Dynasties Society & Culture Ming poetry Ming dynasty painting Four Masters of the Ming dynasty Wu School Zhe
school Chinese lacquerware table Ming presentation porcelain Covered jar with carp design Yongning Temple Stele Economy of the Ming dynasty Ming dynasty Tai
history Islam during the Ming dynasty Other topics House of Zhu History of Ming Ming official headwear Ming Great Wall Sino - Tibetan relations during the Ming
dynasty Wokou Economic history of China Imperial China ( pre-1912 ) Han dynasty Song dynasty Ming dynasty Modern China ( 1912 -- present ) 1912 - 1949 1949 --
present Industrialization Economic Reform Technological and industrial history Contemporary economy Hong Kong Macau Taiwan Financial innovations Paper money
Retrieved from `` https://en.wikipedia.org/w/index.
</item 7>

<item 8>
Economy of the Ming dynasty
The Columbian exchange brought crops such as corn with these foreign crops . During the Ming , specialized areas also popped up planting large numbers of cash
crops that could be sold at markets . Large numbers of peasants abandoned the land to become artisans . The population of the Ming boomed ; estimates for the
population of the Ming range from 160 to 200 million . Rural markets during the Ming ( edit ) Ming agriculture was much changed from the earlier areas ; firstly
, gigantic areas , devoting and specializing in cash crops , sprung up to demand from the new market economy . Secondly , agricultural tools and carts , some
water - powered , help to create a gigantic agricultural surplus which formed the basis of the rural economy . Besides rice , other crops were grown on a large
scale . Although images of autarkic farmers who had no connection to the rest of China may have some merit for the earlier Han and T'ang dynasties , this was
certainly not the case for the Ming dynasty . During the Ming dynasty , the increase in population and the decrease in quality land made it necessary that
farmers make a living off cash crops .
</item 8>

<item 9>
Economy of the Ming dynasty
Some merchants were reputed to have a treasure of 30 million taels . Taxation ( edit ) Ming taxation was light . Taxes on agriculture were only 1 / 30 of
agricultural produce , and were later reduced to 1 / 50 of produce . Taxes on commerce amounted to 1 / 30 of commerce also , but was later reduced to 1.5 % .
These low taxes spurred trade , but severely weakened the state . Salt , as in earlier dynasties , was an important source of state revenue , but required
constant and competent management . With the coming of the Little Ice Age in the 17th century , the state 's low revenues and its inability to raise taxes
caused massive deficits , and large numbers of Ming troops defected or rebelled because they had not been paid . Weakening of the state ( edit ) During the Ming
, the controls imposed on the economy were gradually relaxed . State monopolies on salt and iron ended as these and other industries were privatized . Taxes
were reduced from the high levels under the Mongol Yuan , and the Ming had one of the lowest tax rates ( per person ) in the world .
</item 9>

<item 10>
World population
At the founding of the Ming Dynasty in 1368 , China 's population was reported to be close to 60 million ; toward the end of the dynasty in 1644 , it may have
approached 150 million . England 's population reached an estimated 5.6 million in 1650 , up from an estimated 2.6 million in 1500 . New crops that were brought
to Asia and Europe from the Americas by Portuguese and Spanish colonists in the 16th century are believed to have contributed to population growth . Since their
introduction to Africa by Portuguese traders in the 16th century , maize and cassava have similarly replaced traditional African crops as the most important
staple food crops grown on the continent . The pre-Columbian North American population probably numbered somewhere between 2 million and 18 million . Encounters
between European explorers and populations in the rest of the world often introduced local epidemics of extraordinary virulence . According to the most extreme
scholarly claims , as many as 90 % of the Native American population of the New World died due to Old World diseases such as smallpox , measles and influenza .
</item 10>

<item 11>
Migration in China
Executive Council Shanghai Stock Exchange ( SSE Composite Index ) Shenzhen Stock Exchange ( SZSE Component Index ) Dalian Commodity Exchange Shanghai Metal
Exchange Zhengzhou Commodity Exchange Hedge fund industry Accounting Government institutions National Development and Reform Commission Ministry of Finance
Ministry of Commerce Ministry of Industry and Information Technology SASAC State Administration for Industry and Commerce State Administration of Taxation All -
China Federation of Trade Unions China Council for the Promotion of International Trade General Administration of Customs China Banking Regulatory Commission
China Securities Regulatory Commission China Insurance Regulatory Commission State Administration of Foreign Exchange Statistics All - China Federation of
Industry and Commerce CITIC Group China Investment Corporation National Energy Commission China - Africa Development Fund Development International rankings
Social welfare Poverty Corruption Standard of living Foreign aid Urbanization Internal migration Emigration Rural credit cooperative National economic
initiatives Belt and Road Initiative Go Out policy Made in China 2025 National Innovative Enterprises Youth Business China Regional economic initiatives Pearl
River Delta Economic Zone Bohai Economic Rim China Western Development Rise of Central China Plan Northeast China Revitalization Western Taiwan Straits Economic
Zone Yangtze River Delta Economic Zone Beibu Gulf Economic Rim Central Plains Economic Zone Closer Economic Partnership Arrangements ( Hong Kong ) Mainland and
Macau Closer Economic Partnership Arrangement Events 2005 -- 2011 property bubble
</item 11>

<item 12>
Economy of the Ming dynasty
rebellion Malayan -- Portuguese war Japanese missions to Ming China Ningbo Incident Great Rites Controversy Renyin Plot Jiajing wokou raids Single whip law Late
( 1572 -- 1683 ) Bozhou rebellion Ordos Campaign Japanese invasions of Korea Donglin movement Sino - Dutch conflicts She - An Rebellion Battle of Beijing Qing
conquest of the Ming Battle of Shanhai Pass Southern Ming Government Emperor List Family tree Grand Secretariat Eastern Depot Imperial Clan Court Imperial
Commissioner Grand coordinator Jinyiwei Tusi Military Military conquests of the Ming dynasty Nine Garrisons of the Ming dynasty Shenjiying Gunpowder weapons in
the Ming dynasty Army of the Ming dynasty Special regions Yunnan under Ming rule Fourth Chinese domination of Vietnam Manchuria under Ming rule Compilations &
Documents History of Yuan The Hundred - word Eulogy Huang - Ming Zuxun Yongle Encyclopedia Collected Statutes of the Ming Dynasty Ming Shilu Luso - Chinese
agreement ( 1554 ) Palaces and Mausoleums Forbidden City Chaotian Palace Ming Xiaoling Mausoleum Ming Ancestors Mausoleum Ming tombs Imperial Tombs of the Ming
and Qing Dynasties Society & Culture Ming poetry Ming
</item 12>

<item 13>
Economy of the Ming dynasty
Believing that agriculture was the basis of the economy , Hongwu favored that industry over all else , including that of merchants . After his death , most of
his policies were reversed by his successors . By the late Ming , the state was losing power to the very merchants which Hongwu had wanted to restrict . The
Ming dynasty also engaged in a thriving trade with both Europe and Japan . The amount of silver flowing into the Ming dynasty was estimated by Joseph Needham at
300 million taels , which is equivalent to more than 190 billion dollars in today 's money . In addition to silver , the Ming also imported many European
firearms , in order to ensure the modernness of their weapons . Trade and commerce thrived in this liberalized economy , and was aided by the construction of
canals , roads , and bridges by the Ming government . The Ming saw the rise of several merchant clans such as the Huai and Jin clans , who disposed of large
amounts of wealth . The gentry and merchant classes started to fuse , and the merchants gained power at the expense of the state . Some merchants were reputed
to have a treasure of 30 million taels .
</item 13>

<item 14>
Economy of the Ming dynasty
387 , ISBN 0521243335 . Jump up ^ Brook , Timothy ( 1998 ) , The Confusions of Pleasure : Commerce and Culture in Ming China , Berkeley : University of
California Press , p. 208 , ISBN 0 - 520 - 22154 - 0 . ^ Jump up to : Li Bo , Zheng Yin , `` 5000 years of Chinese history '' , Inner Mongolian People 's
publishing corp , 2001 , ISBN 7 - 204 - 04420 - 7 , pp. 994 -- 997 . ^ Jump up to : Twitchett , Denis ; John K. Fairbank . the Ming dynasty part 2 ( May 1987 )
, The Cambridge History of China , ISBN 978 - 0 - 521 - 24327 - 8 , pp. 497 -- 498 . Jump up ^ Huang , Ray ( 1998 ) , `` The Ming fiscal administration '' , in
Twitchett , Denis and Fairbank , John K. ( eds . )
</item 14>

<item 15>
Economy of the Ming dynasty
Contents ( hide ) 1 Currency 2 Manufactures 2.1 Privatization 2.2 Emergence of wage labor 3 Early encouragement of agriculture under Hongwu 3.1 Emergence of
commercial plantations 3.2 Rural markets during the Ming 4 Trade and investment 4.1 Taxation 4.2 Weakening of the state 4.3 Sprouts of capitalism 5 See also 6
References 7 External links Currency ( edit ) Further information : Ming dynasty coinage The early Ming dynasty attempted to use paper currency , with outflows
of bullion limited by its ban on private foreign commerce . Like its forebears , the currency experienced massive counterfeiting and hyperinflation . ( In 1425
, Ming notes were trading at about 0.014 % of its original value under the Hongwu Emperor . ) The notes remained in circulation as late as 1573 but their
printing was ended in 1450 . Minor coins were minted in base metals , but trade mostly occurred using silver ingots . As their purity and exact weight varied ,
they were treated as bullion and measured in tael .
</item 15>

<item 16>
Economy of the Ming dynasty
The entire foreign trade , which was estimated at up to 300 million taels , provided the Ming with a tax of only about 40,000 taels a year . When the Wanli
Emperor sought to increase the salt tax , his measures were opposed by violence and the eunuchs he sent to collect the tax were beheaded by local officials .
Sprouts of capitalism ( edit ) Investment and capital moved off the land and were poured into ventures . Continuing the trend from the Song , Ming investors
poured large amounts of capital into ventures and reaped high profits . Many Chinese scholars believe the Ming was the dynasty in which the `` sprouts of
capitalism '' emerged in China , only to be suppressed by the Qing Dynastry . This theory was widely promoted by Communist scholars during the Maoist period ,
and suffers from that period 's general condemnation of the Manchu Qing , who were accused of mis - managing the Chinese state in the face of foreign
encroachment .
</item 16>

<item 17>
Economy of the Ming dynasty
However , a second silver contraction occurred in the mid-17th century when King Philip IV began enforcing laws limiting direct trade between Spanish South
America and China at about the same time the new Tokugawa shogunate in Japan restricted most of its foreign exports , cutting off Dutch and Portuguese access to
its silver . The dramatic spike in silver 's value in China made payment of taxes nearly impossible for most provinces . In extremis , the government even
resumed use of paper currency amid Li Zicheng 's rebellion . Manufactures ( edit ) Privatization ( edit ) Another key feature of the Ming manufacturing industry
was privatization . Unlike the Song , in which state - owned enterprises played a large role , the Ming reverted to the old laissez faire policies of the Han by
privatizing the salt and tea industries . By the middle of the Ming dynasty , powerful groups of wealthy merchants had replaced the state as the dominant movers
behind Chinese industry . Emergence of wage labor ( edit ) The Ming government abolished the mandatory forced labor by peasants used in early dynasties and
replaced it with wage labor . A new class of wage laborers sprung up where none had existed before .
</item 17>

<item 18>
Economy of the Ming dynasty
( eds . ) , The Ming Dynasty , 1 398 -- 1644 , Part 2 , The Cambridge History of China , 8 , Cambridge : Cambridge University Press , pp. 106 -- 172 , ISBN 978
- 0 - 521 - 24333 - 9 CS1 maint : Uses editors parameter ( link ) External links ( edit ) China 's GDP in the Ming Dynasty Guan Hanhui David Daokui Li Ming
dynasty topics History Early ( 1368 -- 1435 ) Red Turban Rebellion Ming conquest of Yunnan Ming - Mong Mao War Ming campaign against the Uriankhai Battle of
Buir Lake Ming -- Mong Mao Intervention Jingnan Campaign Ming treasure voyages Ming -- Turpan conflict Ming -- Hồ War Battle of Kherlen Ming -- Kotte War Lam
Sơn uprising Yongle Emperor 's campaigns against the Mongols Rule of Ren and Xuan Middle ( 1435 -- 1572 ) Luchuan -- Pingmian campaigns Tumu Crisis Rebellion of
Cao Qin Miao Rebellions Prince of Anhua rebellion Prince of Ning rebellion Malayan -- Portuguese war Japanese missions to Ming China Ningbo Incident Great Rites
Controversy
</item 18>

<item 19>
Economy of the Ming dynasty
See also ( edit ) Economic history of China Economy of the Han dynasty Economy of the Song dynasty References ( edit ) Jump up ^ Von Glahn , Richard ( 1996 ) ,
Fountain of Fortune : Money and Monetary Policy in China , 1000 -- 1700 , Berkeley : University of California Press , pp. 90 -- 1 , ISBN 0 - 520 - 20408 - 5 .
Jump up ^ Fairbank , John K. ; et al. ( 2006 ) , China : A New History ( 2nd ed . ) , Cambridge : Harvard University Press , p. 134 , ISBN 0 - 674 - 01828 - 1 .
Jump up ^ Atwell , William S. ( 1998 ) , `` Ming China and the Emerging World Economy , c. 1470 -- 1650 '' , The Cambridge History of China , Vol. 8 : The Ming
Dynasty : 1368 -- 1644 , Cambridge : Cambridge University Press , p. 387 , ISBN 0521243335 .
</item 19>

<item 20>
Economy of the Ming dynasty
Taiwan Financial innovations Paper money Retrieved from `` https://en.wikipedia.org/w/index.php?title=Economy_of_the_Ming_dynasty&oldid=819567392 '' Categories
: Ming dynasty Economic history of China Medieval economics 16th - century economic history 17th - century economic history Hidden categories : CS1 maint : Uses
editors parameter Articles needing additional references from October 2010 All articles needing additional references Talk Contents About Wikipedia Čeština Edit
links This page was last edited on 10 January 2018 , at 02 : 37 . Text is available under the Creative Commons Attribution - ShareAlike License ; additional
terms may apply . By using this site , you agree to the Terms of Use and Privacy Policy . Wikipedia ® is a registered trademark of the Wikimedia Foundation ,
Inc. , a non-profit organization . About Wikipedia
</item 20>
=== END ITEM id=cfb0f3a743c95894 ===
