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

=== ITEM id=e10ad4ba7ee880a9 ===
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
However , the Americans could get other materials and fittings from Pittsburgh , which was expanding as a manufacturing center , and smaller guns were borrowed
from the Army . Master Commandant Oliver Hazard Perry had earlier been appointed to command on Lake Erie , through lobbying by Jeremiah B. Howell , the Senior
Senator from Rhode Island , supplanting Lieutenant Elliot . He arrived at Presque Isle to take command at the end of March . Having arranged for the defense of
Presque Isle , he proceeded to Lake Ontario to obtain reinforcements of seamen from Commodore Isaac Chauncey . After commanding the American schooners and
gunboats at the Battle of Fort George , he then went to Black Rock where the American vessels had been released when the British abandoned Fort Erie at the end
of May . Perry had them towed by draft oxen up the Niagara , an operation which took six days , and sailed with them along the shore to Presque Isle . Meanwhile
, Commander Robert Heriot Barclay was appointed to command the British squadron on Lake Erie . Another British officer had already endangered his career by
refusing the appointment as success appeared unlikely .
</item 1>

<item 2>
Battle of Lake Erie
( Four were destroyed when the British captured Black Rock , where they were laid up , following the Battle of Buffalo at the end of 1813 , and four were
boarded and captured in separate incidents on Lake Erie and Lake Huron . ) After the war , there was a bitter quarrel between Perry and Elliot over their
respective parts in the action , mostly fought at second hand in the press . On the British side , Barclay was exonerated of any blame by a court - martial but
was too badly injured to see service again for several years . Reconstructions and memorials ( edit ) In 1820 Lawrence and Niagara were intentionally sunk near
Misery Bay in Lake Erie , as they had `` went to rot . '' In 1875 , Lawrence was raised and moved to Philadelphia , where she was displayed at the 1876
Centennial Exposition . Later that year , the ship burned when the pavilion that housed it caught fire . Although Niagara was raised and restored in 1913 , she
subsequently fell into disrepair . She was eventually disassembled , and portions of her were used in a reconstructed Niagara , which is now on view in Erie ,
Pennsylvania .
</item 2>

<item 3>
Battle of Lake Erie
The Americans lost 27 killed and 96 wounded , of whom 2 later died . Of the vessels involved , the three most battered ( the American brig Lawrence and the
British ships Detroit and Queen Charlotte ) were converted into hospital ships . A gale swept the lake on 13 September and dismasted Detroit and Queen Charlotte
, further shattering the already battered ships . Once the wounded had been ferried to Erie , Lawrence was restored to service for 1814 , but the two British
ships were effectively reduced to hulks . Aftermath ( edit ) This section needs additional citations for verification . Please help improve this article by
adding citations to reliable sources . Unsourced material may be challenged and removed . ( September 2017 ) ( Learn how and when to remove this template
message ) Perry 's vessels and prizes were anchored and hasty repairs were underway near West Sister Island when Perry composed his now famous message to
Harrison . Scrawled in pencil on the back of an old envelope , Perry wrote : Dear General : We have met the enemy and they are ours . Two ships , two brigs ,
one schooner and one sloop .
</item 3>

<item 4>
Battle of Lake Erie
It was one of the biggest naval battles of the War of 1812 . Contents ( hide ) 1 Background 1.1 1812 1.2 1813 1.3 Blockades of Presque Isle and Amherstburg 2
Battle 3 Casualties 4 Aftermath 5 Reconstructions and memorials 6 Reasons for the American victory 7 Order of battle 8 Footnotes 9 Notes 10 References 11
Further reading 12 External links Background ( edit ) 1812 ( edit ) When the war broke out , the British immediately seized control of Lake Erie . They already
had a small force of warships there : the sloop - of - war Queen Charlotte and the brig General Hunter . The schooner Lady Prevost was under construction and
was put into service a few weeks after the outbreak of war . These vessels were controlled by the Provincial Marine , which was a military transport service and
not a naval service . Nevertheless , the Americans lacked any counter to the British armed vessels .
</item 4>

<item 5>
Battle of Lake Erie
Michaels Raid on Havre de Grace Massachusetts Battle of Hampden New York Battle of Big Sandy Creek Battle of Buffalo Battle of Ogdensburg Battle of Plattsburgh
Capture of Fort Niagara Raid on Black Rock Second Battle of Sacket 's Harbor Ohio Battle of Fort Stephenson Copus massacre Siege of Fort Meigs Virginia Battle
of Craney Island Raid on Alexandria Skirmish at Farnham Church Battle of Rappahannock River U.S. territories Alabama Battles of Fort Bowyer Illinois Battle of
Fort Dearborn Battle of Rock Island Rapids Siege of Prairie du Chien Indiana Battle of the Mississinewa Battle of Tippecanoe Battle of Wild Cat Creek Siege of
Fort Harrison Siege of Fort Wayne Michigan Battle of Brownstown Battle of Frenchtown Battle of Mackinac Island Battle of Maguaga Siege of Detroit Siege of Fort
Mackinac Mississippi Battle of Burnt Corn Battle of Callabee Creek Canoe Fight Battle of Holy Ground Battle of Horseshoe Bend Battle of Talladega Battle of
Tallushatchee Battles of Emuckfaw and Enotachopo Creek Fort Mims massacre Kimbell -- James Massacre Missouri Battle of Credit Island Battle of the Sink Hole
British North America Lower Canada Battle of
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
Battle of Lake Erie - wikipedia Battle of Lake Erie Jump to : navigation , search Battle of Lake Erie Part of the War of 1812 Battle of Lake Erie by William
Henry Powell , painted 1865 , shows Oliver Hazard Perry transferring from Lawrence to Niagara Date 10 September 1813 Location Lake Erie , near Put - in - Bay ,
Ohio Result Decisive American victory Belligerents United States United Kingdom Commanders and leaders Oliver Hazard Perry Jesse Elliot Robert Heriot Barclay
Robert Finnis Strength 5 schooners 3 brigs 1 sloop 2 ships 1 brig 2 schooners 1 sloop Casualties and losses 27 killed 96 wounded 1 brig severely damaged 41
killed 93 wounded 306 captured entire squadron captured Detroit frontier Tippecanoe Fort Mackinac ( 1812 ) Brownstown Maguaga Fort Dearborn Detroit Fort
Harrison Fort Wayne Wild Cat Creek Mississinewa Frenchtown Africa Point Fort Meigs Fort Stephenson Lake Erie Thames Longwoods Prairie du Chien Campbell Island
Mackinac Island ( 1814 ) Lake Huron Malcolm 's Mills Naval campaigns of the War of 1812 Atlantic Ocean USS Essex vs HMS Alert USS Constitution vs HMS
</item 7>

<item 8>
Battle of Lake Erie
External links ( edit ) Wikimedia Commons has media related to Battle of Lake Erie . United States Navy portal Rhode Island portal Erie portal Ohio portal War
of 1812 portal History of Canada portal Wikiquote has quotations related to : Battle of Lake Erie `` Log of the Battle of Lake Erie '' by Sailing Master William
Taylor US Brig Niagara Barclay 's court martial records and correspondence Battle of Lake Erie Historical Sources Animated history of the Battle of Lake Erie ``
Erie , Lake , Battle of '' . The American Cyclopædia. 1879 . Conflicts of the War of 1812 Battles of the War of 1812 United States Washington , D.C. Burning of
Washington Georgia Battle of Fort Peter Louisiana Battle of New Orleans Siege of Fort St. Philip Maryland Battle of Baltimore Battle of Bladensburg Battle of
Caulk 's Field Battle of North Point Battle of St.
</item 8>

<item 9>
Battle of Lake Erie
Naval campaigns of the War of 1812 Atlantic Ocean USS Essex vs HMS Alert USS Constitution vs HMS Guerriere Capture of HMS Frolic USS United States vs HMS
Macedonian USS Constitution vs HMS Java Sinking of HMS Peacock Rappahannock River Capture of USS Chesapeake Capture of HMS Dominica Capture of USS Argus Capture
of HMS Boxer Capture of USS Frolic Capture of HMS Epervier Sinking of HMS Reindeer Sinking of HMS Avon Fayal Capture of USS President Capture of HMS Cyane and
HMS Levant Capture of HMS Penguin Capture of East India Company ship Nautilus East Coast Chesapeake Bay Alexandria Baltimore Hampden Fort Peter Great Lakes /
Saint Lawrence River Lake Ontario 1st Sacket 's Harbor York Fort George 2nd Sacket 's Harbor Lake Erie Fort Oswego Lake Huron Lake Champlain West Indies / Gulf
Coast La Guaira 1st Fort Bowyer Action of 13 December 1814 Lake Borgne New Orleans Fort St.
</item 9>

<item 10>
Battle of Lake Erie
Another British officer had already endangered his career by refusing the appointment as success appeared unlikely . Barclay missed a rendezvous with Queen
Charlotte at Point Abino and was forced to make the tedious journey to Amherstburg overland , arriving on 10 June . He brought with him only a handful of
officers and seamen . When he took command of his squadron , the crews of his vessels numbered only seven British seamen , 108 officers and men of the
Provincial Marine ( whose quality Barclay disparaged ) , 54 men of the Royal Newfoundland Fencibles and 106 soldiers , effectively landsmen , from the 41st Foot
. Nevertheless , he immediately set out in Queen Charlotte and Lady Prevost . He first reconnoitred Perry 's base at Presque Isle and determined that it was
defended by 2,000 Pennsylvania militia , with batteries and redoubts . He then cruised the eastern end of Lake Erie , hoping to intercept the American vessels
from Black Rock . The weather was hazy , and he missed them .
</item 10>

<item 11>
Battle of Lake Erie
James Massacre Missouri Battle of Credit Island Battle of the Sink Hole British North America Lower Canada Battle of the Chateauguay First Battle of Lacolle
Mills Second Battle of Lacolle Mills Upper Canada Battle of Beaver Dams Battle of Chippawa Battle of Cook 's Mills Battle of Crysler 's Farm Battle of Fort
George Battle of Frenchman 's Creek Battle of Longwoods Battle of Lundy 's Lane Battle of Malcolm 's Mills Battle of Queenston Heights Battle of Stoney Creek
Battle of the Thames Battle of York Capture of Fort Erie Raid on Elizabethtown Raid on Port Dover Raid on Gananoque Siege of Fort Erie Spanish Empire Spanish
Florida Battle of Pensacola Naval battles Atlantic Ocean Capture of HMS Boxer Capture of HMS Cyane Capture of HMS Epervier Capture of HMS Frolic Capture of HMS
Penguin Capture of HMS Dominica Capture of USS Argus Capture of USS Chesapeake Capture of USS President Chesapeake Bay Flotilla USS Constitution vs HMS Java
Sinking of HMS Avon Battle of Fayal Sinking of HMS Peacock Sinking of HMS Reindeer USS Constitution vs HMS Guerriere USS United States vs HMS Macedonian
Caribbean Sea Battle of La Guaira Great Lakes Battle of Lake Erie
</item 11>

<item 12>
Battle of Lake Erie
Nevertheless , the Americans lacked any counter to the British armed vessels . The only American warship on Lake Erie , the brig Adams , was not ready for
service at the start of the war , and when the American army of Brigadier General William Hull abandoned its invasion of Canada , Adams was pinned down in
Detroit by the British batteries at Sandwich on the Canadian side of the Detroit River . The British Major - General Isaac Brock used his control of the lake to
defeat Hull 's army at the Siege of Detroit , by cutting the American supply lines and rapidly transferring himself and some reinforcements to Amherstburg from
where they launched a successful landing on the American side of the Detroit River . The British took Adams when Detroit was surrendered , renaming her Detroit
. Together with the brig Caledonia , which had been commandeered from the Canadian North West Company , she was boarded and captured near Fort Erie on 9 October
, by American sailors and soldiers led by Lieutenant Jesse Elliot . Detroit ran aground on an island in the middle of the Niagara River and was set on fire to
prevent her being recaptured . Caledonia was taken to the navy yard at Black Rock and commissioned into the United States Navy .
</item 12>

<item 13>
Battle of Lake Erie
The weather was hazy , and he missed them . During July and August , Barclay received two small vessels , the schooner Chippeway and the sloop Little Belt ,
which had been reconstructed at Chatham on the Thames River and attempted to complete the ship - rigged corvette HMS Detroit at Amherstburg . Because the
Americans controlled Lake Ontario and occupied the Niagara Peninsula in early 1813 , supplies for Barclay had to be carried overland from York . The American
victory earlier in the year at the Battle of York resulted in the guns ( 24 - pounder carronades ) intended for Detroit falling into American hands . Detroit
had to be completed with a miscellany of guns from the fortifications of Amherstburg . Barclay claimed at his court martial that these guns lacked flintlock
firing mechanisms and matches , and that they could be fired only by snapping flintlock pistols over powder piled in the vent holes . Barclay repeatedly
requested men and supplies from Commodore James Lucas Yeo , commanding on Lake Ontario , but received very little .
</item 13>

<item 14>
Battle of Lake Erie
Also present at Black Rock were the schooners Somers and Ohio and the sloop - rigged Trippe , which had all been purchased by the United States Navy and were
being converted into gunboats . While the British held Fort Erie and the nearby batteries which dominated the Niagara River , all these vessels were pinned down
and unable to leave Black Rock . Late in 1812 , Paul Hamilton , the United States Secretary of the Navy had received long - time American lake mariner Daniel
Dobbins , who had escaped capture at Detroit and brought information on the British forces on Lake Erie . Dobbins recommended the bay of Presque Isle in Erie ,
Pennsylvania as a naval base on the lake . ( `` Presqu'isle '' is French for `` peninsula '' , literally `` almost an island '' ) . Dobbins was dispatched to
build four gunboats there , although Lieutenant Elliot objected to the lack of facilities . Commodore Isaac Chauncey had been appointed to command of the United
States naval forces on the Great Lakes in September 1812 .
</item 14>

<item 15>
Battle of Lake Erie
Hambleton had the flag sewn by women of Erie , and presented it to Perry the day before the battle . The flag would become an icon in American naval history .
Battle ( edit ) Movements of the squadrons of Perry and Barclay on the morning of 10 September On the morning of 10 September , the Americans saw Barclay 's
vessels heading for them , and got under way from their anchorage at Put - in - Bay . The wind was light . Barclay initially held the weather gauge , but the
wind shifted and allowed Perry to close and attack . Both squadrons were in line of battle , with their heaviest vessels near the centre of the line . Perry
hoped to get his two largest brigs , his flagship Lawrence and Niagara , into carronade range quickly , but in the light wind his vessels were making very
little speed and Lawrence was battered by the assortment of long guns mounted in Detroit for at least 20 minutes before being able to reply effectively . When
Lawrence was finally within carronade range at 12 : 45 , her fire was not as effective as Perry hoped , her gunners apparently having overloaded the carronades
with shot .
</item 15>

<item 16>
Battle of Lake Erie
Fort Bowyer Action of 13 December 1814 Lake Borgne New Orleans Fort St. Philip 2nd Fort Bowyer Pacific Ocean James Island Charles Island Nuku Hiva Downes
Expedition Porter Expedition Typee Valley Valparaiso ( Capture of USS Essex ) Seringapatam Mutiny Action of 9 May 1814 The Battle of Lake Erie , sometimes
called the Battle of Put - in - Bay , was fought on 10 September 1813 , in Lake Erie off the coast of Ohio during the War of 1812 . Nine vessels of the United
States Navy defeated and captured six vessels of the British Royal Navy . This ensured American control of the lake for the rest of the war , which in turn
allowed the Americans to recover Detroit and win the Battle of the Thames to break the Indian confederation of Tecumseh . It was one of the biggest naval
battles of the War of 1812 .
</item 16>

<item 17>
Battle of Lake Erie
USS United States vs HMS Macedonian Caribbean Sea Battle of La Guaira Great Lakes Battle of Lake Erie Battle of Fort Oswego Engagements on Lake Huron
Engagements on Lake Ontario First Battle of Sacket 's Harbor Gulf Coast Action of 13 December 1814 Battle of Lake Borgne Pacific Ocean Action off James Island
Action off Charles Island Nuku Hiva Campaign Battle of Valparaiso ( Capture of USS Essex ) See also : American Indian Wars , Creek War , Napoleonic Wars , and
Tecumseh 's War Portal definition textbooks quotes source texts media news stories Coordinates : 41 ° 39 ′ 44 '' N 82 ° 49 ′ 30 '' W ﻿ / ﻿ 41.66222 ° N 82.82500
° W ﻿ / 41.66222 ; - 82.82500 Retrieved from `` https://en.wikipedia.org/w/index.
</item 17>

<item 18>
Battle of Lake Erie
144 - 145 . Vessels ' commanders from the same source , p. 146 Notes ( edit ) Jump up ^ Copes 1994 , p. 63 . ^ Jump up to : Roosevelt 2004 , pp. 260 -- 261 .
Jump up ^ Elliott to Hamiliton , Oct. 9th , 1812 in Dudley ( ed . ) , William S . The Naval War of 1812 : A Documentary History . 1 . pp. 327 -- 331 . CS1 maint
: Extra text : authors list ( link ) ^ Jump up to : Roosevelt 2004 , p. 141 . ^ Jump up to : Elting 1995 , p. 90 . Jump up ^ Malcomson 1998 , p. 74 . Jump up ^
Forester 2005 , p. 136 . Jump up ^ Forester 2005 , p. 143 . Jump up ^ Forester 2005 , p. 137 . Jump up ^ Hitsman 1999 , p. 166 .
</item 18>

<item 19>
Battle of Lake Erie
The British army under Procter had made preparations to abandon its positions even before Procter knew the result of the battle . In spite of exhortations from
Tecumseh , who led the confederation of Indian tribes allied to Britain , Procter had already abandoned Amherstburg and Detroit and began to retreat up the
Thames River on 27 September . Lacking supplies , Tecumseh 's Indians had no option but to accompany him . Harrison caught up with Procter 's retreating force
and defeated them on 5 October at the Battle of the Thames , where Tecumseh was killed , as was his second - in command and most experienced warrior , Wyandot
Chief Roundhead . The victory on Lake Erie had disproportionate strategic import . The Americans controlled Lake Erie for the remainder of the war . This
accounted for much of the Americans ' successes on the Niagara peninsula in 1814 and also removed the threat of a British attack on Ohio , Pennsylvania , or
Western New York . However , an expedition in 1814 to recover Mackinac Island on Lake Huron failed , and the Americans lost eight of their smaller vessels and
prizes .
</item 19>

<item 20>
Battle of Lake Erie
He made one brief visit to Erie on 1 January 1813 where he approved Dobbins 's actions and recommended collecting materials for a larger vessel , but then
returned to Lake Ontario where he afterwards concentrated his energies . 1813 ( edit ) In January 1813 , William Jones ( who had replaced Hamilton as the United
States Secretary of the Navy ) ordered the construction of two brig - rigged corvettes at Presque Isle , and transferred shipwright Noah Brown there from
Sackets Harbor on Lake Ontario to take charge of construction . Other than their rig and crude construction ( such as using wooden pegs instead of nails because
of shortages of the latter ) , the two brigs were close copies of the contemporary USS Hornet . The heaviest armament for the ships came from foundries on
Chesapeake Bay , and were moved to Presque Isle only with great difficulty . ( The Americans were fortunate in that some of their largest cannon had been
dispatched shortly before raiding parties under Rear - Admiral George Cockburn destroyed a foundry at Frenchtown on the eastern seaboard . )
</item 20>
=== END ITEM id=e10ad4ba7ee880a9 ===

=== ITEM id=cfced8d96ab3cd0e ===
Gold sentences and facts:
Sentence 0: Vaugier appeared in Need for Speed : Carbon as Nikki . She is the girlfriend of the antagonist in the game ( love interest of the protagonist ) .
  Fact 0.0: Vaugier appeared in Need for Speed: Carbon as Nikki.
  Fact 0.1: Nikki is the girlfriend of the antagonist in Need for Speed: Carbon.
  Fact 0.2: Nikki is the love interest of the protagonist in Need for Speed: Carbon.
Sentence 1: Year Title Role Notes 2006 Need for Speed : Carbon Nikki Voice , Mo - Cap , & Likeness 2015 Dying Light Jade Mo - Cap 2015 Hellraid Maine , The Female Kin Voice
  Fact 1.0: The filmography table lists a 2006 role as Nikki in Need for Speed: Carbon, with notes Voice, Mo-Cap, & Likeness.
  Fact 1.1: The filmography table lists a 2015 role as Jade in Dying Light, with notes Mo-Cap.
  Fact 1.2: The filmography table lists a 2015 role as Maine, The Female Kin in Hellraid, with notes Voice.

Retrieved items:
<item 1>
During a Deadpool 2 stunt, Joi “SJ” Harris, portraying Domino, was not wearing a helmet because the character had none in the scene and there was no time to
make one that fit under her wig. She had two days of rehearsal and five attempts on the accident day. An experienced stunt double was available, but Harris was
chosen partly because her skin tone matched actress Zazie Beetz’s—a decision stunt professionals criticized, noting motorcycle-racing experience did not ensure
stunt expertise. Filming
</item 1>

<item 2>
Krysten Ritter
Ritter described her character Carol , Lily 's sister , as `` the outcast '' , and `` an ' 80s Sunset Strip rocker '' to Access Hollywood . The series was not
picked up by the network for the 2009 -- 10 season . Ritter co-starred as Jane Margolis on the second season of AMC 's drama series Breaking Bad , and starred
in the film How to Make Love to a Woman ( 2009 ) , based on a best - selling book by adult film star Jenna Jameson . She also co-starred with Jason Behr in the
independent film The Last International Playboy ( 2009 ) , as Ozzy , a drug addict . Ritter sold a television pilot that she wrote based on her experiences as a
model , named Model Camp . She appeared in the comedy web series Woke Up Dead in 2009 , playing Cassie alongside Jon Heder as Drex . In 2010 , Ritter starred in
the television series Gravity alongside Ivan Sergei , Ving Rhames , and Rachel Hunter , playing the sharp and quirky Lily . The Starz comedy - drama centers on
a group of out - patient suicide survivors .
</item 2>

<item 3>
The Dukes of Hazzard (film)
The characters are now campus security officers , who give a warning to the Duke boys for driving too slowly . Paul Soter appears as TV newsman Rick Shakely ,
who is reporting from the Hazzard Road Rally . Charlie Finn , who played a dimwitted fast - food employee in Super Troopers , appears as a dimwitted geology
student who assists the Duke boys with the coal samples . Other notable cameos During the bar - fight scene , Indy - car driver A.J. Foyt IV appears as himself
. Bloopers roll under the ending credits , one of which features Rip Taylor interrupting the bedroom scene with Luke and the two college girls . Taylor had
previously appeared with Knoxville in Jackass : The Movie . Production ( edit ) Stunts ( edit ) Knoxville said he was initially reluctant to take on the role ,
but was persuaded by script changes and the presence of Dan Bradley as stunt coordinator and second unit for the car chase scenes . Knoxville praised him ,
saying , `` everyone in Hollywood wants Dan Bradley to shoot their car stuff '' . Locations ( edit ) The majority of the film was shot in and around Clinton ,
Louisiana .
</item 3>

<item 4>
Emmanuelle Vaugier
She has an older brother , Jason Vaugier . Career ( edit ) Television ( edit ) Vaugier played the role of young , upstart model Maria Alcobar in a 1996 episode
of Highlander : The Series . In 2004 , she played Lindsey Kellogg on the short - lived Fox Television series North Shore . She has also had guest - star spots
on Veronica Mars , Supernatural , The Outer Limits , Higher Ground , Andromeda , and Charmed . She also appeared in the Emmy Award nominated miniseries The
Beach Boys : An American Family where she portrayed Mike Love 's wife , Suzanne . Vaugier also completed a starring role in MOW Veiled Truth for the Lifetime
Network . She is also known for her role during the first two seasons of One Tree Hill , as Nicki , Jake 's ( Bryan Greenberg ) ex-girlfriend and mother to
their child , Jenny . From 2005 - 2015 , Vaugier guest starred in Twelve episodes of CBS 's hit sitcom Two and a Half Men as Mia , a ballet teacher with whom
Charlie Harper fell in love and almost married .
</item 4>

<item 5>
8 Mile (film)
Mekhi Phifer as Future , Jimmy 's closest friend and the rap battle host Brittany Murphy as Alex Latourno , Jimmy 's love interest Kim Basinger as Stephanie ,
Jimmy and Lily 's mother Anthony Mackie as Papa Doc Michael Shannon as Greg Buehl , Stephanie 's boyfriend Eugene Byrd as Wink Evan Jones as Cheddar Bob , Jimmy
's friend Omar Benson Miller as Sol George , Jimmy 's friend and Iz 's brother De'Angelo Wilson as DJ Iz , Jimmy 's friend and Sol 's brother Taryn Manning as
Janeane , Jimmy 's ex-girlfriend Proof as Lil ' Tic Xzibit as Mike ( Male Lunch Truck Rapper ) Craig Chandler as Paul Obie Trice as Male parking lot rapper
Chloe Greenfield as Lily , Jimmy 's sister John Singleton as Bouncer Miz Korona as Vanessa ( Female Lunch Truck Rapper ) Brandon T. Jackson ( uncredited ) as a
Chin Tiki club - foe Music ( edit ) Main article : Music from and Inspired by the Motion Picture 8 Mile Music from and Inspired by the Motion Picture 8 Mile is
the soundtrack to 8 Mile .
</item 5>

<item 6>
Emmanuelle Vaugier
Stine 's The Haunting Hour Abigail Episode 1.06 : `` The Red Dress '' 2011 Killer Mountain Kate TV movie 2012 It 's Christmas , Carol ! Carol Huffman TV movie
2013 The Mentalist Melissa Enfield Episode 5.16 : `` There Will Be Blood '' 2013 Clara 's Deadly Secret Helen TV movie 2013 Hidden Away Alexandra Cole /
Stephanie Bennett TV movie 2015 My Stepdaughter Jill TV movie 2015 Mistresses Niko Recurring role ; 6 episodes 2016 Love In Paradise Heather Twain TV movie 2016
Stranger in the House Jade TV movie 2016 His Double Life Linda TV movie 2016 Love in the Vineyard ( Heart Felt ) Molly TV movie 2017 Rogue Regan Recurring role
; 7 episodes 2017 Washed Away Gabrielle Video Games ( edit ) Year Title Role Notes 2006 Need for Speed : Carbon Nikki Voice , Mo - Cap , & Likeness 2015 Dying
Light Jade Mo - Cap 2015 Hellraid Maine , The Female Kin Voice References ( edit ) Jump up ^ `` Archived copy '' .
</item 6>

<item 7>
Deadpool 2
Harris was not wearing a helmet because the character she was portraying , Domino , does not wear one in the scene , and there had not been time since she
joined the film to create one for her to fit underneath the Domino wig . She had two full days of rehearsing the stunt as well as five more attempts on the day
of the accident . Veteran stunt double Melissa Stubbs had been available and willing to do the stunt , but the inexperienced Harris was preferred due to her
skin color being a match for Beetz . This decision was criticized by multiple stunt professionals , with many noting that Harris ' experiences racing
motorcycles did not necessarily qualify her as an able stunt performer . Production on the film was shut down immediately after the incident , but resumed two
days later . With this news also came reports that the film 's crew were `` enduring very long hours '' and were `` exhausted by the schedule '' , with a member
of the studio confirming that some days had gone beyond the scheduled 12 -- 13 hours filming , up to 15 -- plus hours .
</item 7>

<item 8>
The Eboladrome track was modified after an unexploded WWII bomb was found. Series one’s American test driver, former NASCAR racer Mike Skinner, was replaced by
British driver Abbie Eaton after poor reception. Skinner set a 1:26.2 lap in a BMW M2; a Porsche 918 later beat it by two seconds. In hypercar tests, Jérôme
d’Ambrosio timed laps, and Hammond’s 918 beat Clarkson’s McLaren P1, prompting a
</item 8>

<item 9>
Krysten Ritter
The The Last International Playboy Ozzy 2008 27 Dresses Gina the goth 2008 What Happens in Vegas Kelly 2009 Glock Beretta Short film 2009 Confessions of a
Shopaholic Suze Cleath - Stuart She 's Out of My League Patty How to Make Love to a Woman Lauren 2011 Killing Bono Gloria 2011 Life Happens Kim Also writer and
co-producer 2011 Margaret Shopgirl 2012 BuzzKill Nicole 2012 Vamps Stacy Daimen 2012 Refuge Amy 2014 Listen Up Philip Melanie 2014 Veronica Mars Gia Goodman
2014 Asthma Ruby 2014 Search Party Christy 2014 Big Eyes DeAnn 2017 Hero , The The Hero Lucy Television ( edit ) Year Title Role Notes Whoopi Brynn Episode : ``
The Squatters '' One Life to Live Kay 4 episodes Law & Order Tracy Warren Episode : `` Everybody Loves Raimondo 's '' Tanner on Tanner Saleswoman 2 episodes
2005 Jonny Zero Quinn Episode : `` Pilot '' 2005 -- 2006 Veronica Mars Gia Goodman Recurring role ; 8 episodes 2006 Bedford Diaries ,
</item 9>

<item 10>
The Divergent Series
`` I wanted to break it and say , ' It 's OK , I 'm really fun . I promise . ' But I thought , just for today , I 'd let them think that I am a complete bitch .
'' On March 25 , 2013 , Ben Lamb was cast as Edward , Ben Lloyd - Hughes as Will , and Christian Madsen as Al . In April 2013 , Ashley Judd and Tony Goldwyn
joined the cast as Natalie and Andrew Prior , Beatrice 's parents . In 2014 , the cast for the second film was announced . On May 12 , 2014 , it was announced
that Octavia Spencer joined the cast as Amity representative Johanna Reyes . Late May 2014 , Suki Waterhouse and Jonny Weston were cast as Marlene and Edgar
respectively . Early June 2014 , Stephanie Leigh Schlund announced that she was cast in the film as a member of the Amity , and Naomi Watts and Daniel Dae Kim
joined the cast as Evelyn Johnson and Jack Kang . On June 9 , 2014 , Rosa Salazar joined the cast as Lynn .
</item 10>

<item 11>
Emmanuelle Vaugier
Alexandra `` Nightingale '' Morgan 2005 Saw II Addison Corday 2007 Unearthed Sheriff Annie Flynn 2007 Saw IV Addison Corday 2008 Blonde and Blonder Cat 2008
Bachelor Party 2 : The Last Temptation Eva Direct to video 2008 Far Cry Valerie Cardinal 2009 Dolan 's Cadillac Elizabeth Mirrors 2 Elizabeth Reigns Direct to
video Hysteria Jennifer A Nanny for Christmas Ally Leeds 2011 Where the Road Meets the Sun Lisa 2011 French Immersion Jennifer Yates 2012 Stolen Child Amanda
Direct to video 2013 Absolute Deception Rebecca 2013 Susie 's Hope Donna Smith Lawrence 2014 Teen Lust Shelley 2014 Saul : The Journey to Damascus Mary
Magdalene 2015 My Stepdaughter Jill 2016 Destruction : Los Angeles Margot Taylor Television ( edit ) Year Title Role Notes 1995 A Family Divided Rosalie Frank
TV movie 1995 Highlander : The Series Maria Alcobar Episode 4.10 : `` Chivalry '' Madison Noella D'Angelo Recurring role ;
</item 11>

<item 12>
Deadpool 2
Director David Leitch called the dynamic between Cable and Deadpool `` sort of classic buddy - cop fare '' , and compared them to the characters portrayed by
Nick Nolte and Eddie Murphy , respectively , in 48 Hrs. ( 1982 ) . Brolin signed a four - film deal to play the character , and described his appearance here as
just the introduction for the character , with `` three more movies to reveal more . '' Morena Baccarin as Vanessa : An escort and Wilson 's fiancée . Julian
Dennison as Russell : A young mutant being hunted by Cable . Dennison was the only actor that the creative team considered for the role , with Russell `` sort
of a tailor - made character '' for the actor . Zazie Beetz as Neena Thurman / Domino : A mercenary with the mutant ability to manipulate luck , who joins
Deadpool 's X-Force team . Leitch described the film 's version of the character as Beetz ' own `` real fun interesting take '' .
</item 12>

<item 13>
Casting announcements included Maggie Q as Tori, Zoë Kravitz as Christina, Ansel Elgort as Caleb, Ray Stevenson as Marcus Eaton, Jai Courtney as Eric, Miles
Teller as Peter, and Mekhi Phifer as Dauntless leader Max. Kate Winslet joined as Jeanine Matthews after talks began in January 2013. She noted she had never
played a villain before and used her late arrival on set to seem aloof around her co-stars.
</item 13>

<item 14>
May races longboarders uphill in a Kia Stinger GT and wins, while he and Hammond invent office-park racing. Casey Anderson beats Hugh Bonneville in Celebrity
Face Off. Clarkson showcases the Bugatti Chiron’s speed during a jet-set trip. SUV tests find them slower than a BMW, unsuitable for dogs, and slower than a
horse; a mountain boat race ends with Clarkson’s borrowed Ford Raptor winning after May’s boat sinks. Clarkson reviews the Tesla Model X, and Rory
</item 14>

<item 15>
Sing (2016 American film)
Scarlett Johansson as Ash , a teenage porcupine punk rocker who takes part in an alternative - rock music duo with her boyfriend Lance . John C. Reilly as Eddie
Noodleman , a sheep and Buster 's friend who doubts the future of the theater . Tori Kelly as Meena , a teenage elephant with an exquisite singing voice and
severe stage fright . Taron Egerton as Johnny , a teenage gorilla who wants to sing , though his father would rather have him follow his criminal footsteps .
Jennifer Saunders as Nana Noodleman , a sheep and Eddie 's grandmother who was a singer in her glory days . Jennifer Hudson as Young Nana Garth Jennings as Miss
Crawly , an elderly iguana with a glass eye who is Buster 's administrative assistant . Peter Serafinowicz as Big Daddy , a gorilla gang leader who wants his
son Johnny to follow in his crime business . Nick Kroll as Gunter , a passionate dancing pig who is partnered with Rosita for the show . Beck Bennett as Lance ,
a porcupine and Ash 's boyfriend .
</item 15>

<item 16>
The Divergent Series cast expanded in 2013 with Ben Lamb as Edward, Ben Lloyd-Hughes as Will, Christian Madsen as Al, and Ashley Judd and Tony Goldwyn as
Beatrice’s parents. For the second film, Octavia Spencer joined as Johanna Reyes; Suki Waterhouse as Marlene; Jonny Weston as Edgar; Stephanie Leigh Schlund as
an Amity member; Naomi Watts as Evelyn Johnson; Daniel Dae Kim as Jack Kang; and Rosa
</item 16>

<item 17>
The Divergent Series
Cast ( edit ) On March 11 , 2013 , it was announced that the roles of Tori , Christina , and Caleb had gone to Maggie Q , Zoë Kravitz , and Ansel Elgort ,
respectively . Ray Stevenson , Jai Courtney and Aaron Eckhart were announced to be in talks to join the cast on March 15 , 2013 , Stevenson and Courtney joined
the cast as Marcus Eaton and Eric , respectively . That same day , Miles Teller was cast as Peter . The studio 's announcement included a bit of casting news :
Mekhi Phifer will play Dauntless leader Max . Kate Winslet was announced to be in talks on January 24 , 2013 . Later it was confirmed that she would portray
Jeanine Matthews . Talking about playing the negative character for the first time , Winslet said , `` I 'm no idiot . The idea went through my head that I have
never played a baddie before , I was almost kind of surprised . '' Since Winslet joined the filming late , she used that distance from her co-stars to appear
aloof on the first day of her shoot .
</item 17>

<item 18>
Deadpool 2
`` ' Deadpool 2 ' Stunt Crash Victim ID 'd As First African - American Female Pro Road Racer ; Director & Fox `` Deeply Saddened '' -- Update `` . Deadline.com
. Archived from the original on August 15 , 2017 . Retrieved August 15 , 2017 . ^ Jump up to : Patten , Dominic ; Busch , Anita ( August 15 , 2017 ) . `` '
Deadpool 2 ' To Start Production 48 Hours After Stunt Driver Killed '' . Deadline.com . Archived from the original on August 16 , 2017 . Retrieved August 16 ,
2017 . Jump up ^ Johnson , Scott ( August 16 , 2017 ) . `` ' Deadpool 2 ' Motorcycle Death Leaves Stunt Community Asking Tough Questions '' . Deadline.com .
Archived from the original on August 17 , 2017 . Retrieved August 17 , 2017 . Jump up ^ Reynolds , Ryan ( @ VancityReynolds ) ( August 1 , 2017 ) .
</item 18>

<item 19>
Deadpool 2
Beetz began `` doing strength conditioning , so that 's like working out everyday '' when she got the role , for which she has to `` be shooting guns , I fight
and a lot of that movement is full body and physical . '' T.J. Miller as Weasel : Wilson 's best friend , the owner of a bar frequented by mercenaries . Brianna
Hildebrand as Negasonic Teenage Warhead : A teenage X-Man with the mutant power to detonate atomic bursts from her body , she is now a `` new level of X-Men ''
after being a trainee in the first film . Hildebrand felt that `` it 's cool that she 's grown and matured and she still has so much of this essence of a punk
kid '' from the first film , and added that the character would have a `` cooler '' costume in the sequel . Jack Kesy as Black Tom Cassidy : A mutant who can
manipulate energy through plants . Stefan Kapičić as the voice of Colossus : An X-Man with the mutant ability to transform his entire body into organic steel .
</item 19>

<item 20>
Emmanuelle Vaugier
She appeared in the film 40 Days and 40 Nights , which starred Josh Hartnett . She had starring roles in Suddenly Naked , in which she plays a Latin pop
sensation ; the TV - movie Mindstorm , a science - fiction thriller ; and Ripper , a psychological thriller about students who mysteriously disappear after
enrolling in a class about serial killers . She stars also in the sequel to Mirrors , which is directed by Victor Garcia . Maxim magazine featured her on the
cover of the February 2006 issue in the United States . Three months later , she landed spot # 31 on their annual Hot 100 list . Games ( edit ) Vaugier appeared
in Need for Speed : Carbon as Nikki . She is the girlfriend of the antagonist in the game ( love interest of the protagonist ) .
</item 20>
=== END ITEM id=cfced8d96ab3cd0e ===

=== ITEM id=a4f61972ece89cb0 ===
Gold sentences and facts:
Sentence 0: Large denominations of United States currency greater than $100 were circulated by the United States Treasury until 1969 . Since then , U.S. dollar banknotes have only been issued in seven denominations : $1 , $2 , $5 , $10 , $20 , $50 , and $100 .
  Fact 0.0: Large denominations of United States currency greater than $100 were circulated by the United States Treasury until 1969.
  Fact 0.1: Since 1969, U.S. dollar banknotes have only been issued in seven denominations.
  Fact 0.2: The seven denominations of U.S. dollar banknotes issued since 1969 are $1, $2, $5, $10, $20, $50, and $100.

Retrieved items:
<item 1>
Large denominations of United States currency
2230b Chase - Salmon Salmon P. Chase 010000 $10,000 GC 1928 Fr. 2411 Chase - Salmon Salmon P. Chase 010000 $10,000 GC 1934 Fr. 2412 Chase - Salmon Salmon P.
Chase 100000 $100,000 GC 1934 Fr. 2413 Wilson - Woodrow Woodrow Wilson ( G.F.C. Smillie ) Reverse ( Frederick Pauling ) See also ( edit ) Numismatics portal
Currency of the United States Gold certificate Fake denominations Silver certificate ( United States ) Silver standard Treasury Note ( 1890 -- 91 ) References (
edit ) Footnotes ( edit ) Jump up ^ One hundred $10,000 bills were on display for many years by Benny Binion at Binion 's Horseshoe casino in Las Vegas , Nevada
, where they were encased in acrylic . The display has since been dismantled and the bills sold to private collectors .
</item 1>

<item 2>
Large denominations of United States currency
See history of the United States dollar . Passive retirement ( edit ) Although they are still legal tender in the United States , high - denomination bills were
last printed on December 27 , 1945 , and officially discontinued on July 14 , 1969 , by the Federal Reserve System , due to ' lack of use ' . The $5,000 and
$10,000 effectively disappeared well before then . The Federal Reserve began taking high - denomination currency out of circulation ( destroying large bills
received by banks ) in 1969 . As of May 30 , 2009 , only 336 $10,000 bills were known to exist ; 342 remaining $5,000 bills ; and 165,372 remaining $1,000 bills
. Due to their rarity , collectors often pay considerably more than the face value of the bills to acquire them . Some are in museums in other parts of the
world . For the most part , these bills were used by banks and the Federal government for large financial transactions . This was especially true for gold
certificates from 1865 to 1934 .
</item 2>

<item 3>
Large denominations of United States currency
Large denominations of United States currency - wikipedia Large denominations of United States currency Jump to : navigation , search This article needs
additional citations for verification . Please help improve this article by adding citations to reliable sources . Unsourced material may be challenged and
removed . ( February 2016 ) ( Learn how and when to remove this template message ) Large denominations of United States currency greater than $100 were
circulated by the United States Treasury until 1969 . Since then , U.S. dollar banknotes have only been issued in seven denominations : $1 , $2 , $5 , $10 , $20
, $50 , and $100 . Contents ( hide ) 1 Overview and history 2 Public versus institutional use 3 Passive retirement 4 In popular culture 5 High - denomination (
HD ) banknote issuing data 6 High - denomination United States banknotes 7 See also 8 References 8.1 Footnotes 8.2 Notes 8.3 Bibliography 9 External links
Overview and history ( edit ) Large - denomination currency ( i.e.
</item 3>

<item 4>
Large denominations of United States currency
In popular culture ( edit ) Before they were ' retired ' , host Monty Hall regularly tempted or teased contestants on Let 's Make a Deal with a $1,000 bill
featuring Grover Cleveland . High - denomination ( HD ) banknote issuing data ( edit ) Key to high denomination banknote type abbreviations Abbr Type Size
Series dates High denomination series date Comments $500 $1,000 $5,000 $10,000 $100,000 LT Legal tender Large 1862 -- 1923 1862 1863 1869 1874 1875 1878 1880
1862 1863 1869 1878 1880 1878 1878 -- CITN Compound interest treasury note Exception 1863 -- 1864 1863 1864 1864 -- -- -- IBN Interest bearing note Exception
1861 -- 1865 1861 1863 1864 1865 1861 1863 1864 1865 1861 1863 1864 1865 -- -- SC Silver certificate Large 1878 -- 1923 1878 1880 1878 1880
</item 4>

<item 5>
Large denominations of United States currency
379c Meade - George George Meade ( Charles Burt ) 2 known ( variety ) 3 known ( type ) 001000 $1,000 NBN 1865 -- 75 Fr. 465 Proof zScott - Winfield - Washington
- George Scott entering City of Mexico ( left ) ( Alfred Jones ) United States Capitol ( right ) ( James Smillie ) Washington resigning his commission ( rev ) (
Frederick Girsch ) Unknown 001000 $1,000 FRN 1918 Fr. 1133d Hamilton - Alexander Alexander Hamilton ( G.F.C. Smillie ) Eagle ( rev ) ( Marcus W. Baldwin )
001000 $1,000 GC 1863 Fr. 1166e Proof zEagle - shield - Justice - scales Eagle with shield or E Pluribus Unum ( Charles Skinner ) Justice with scales Unique
001000 $1,000 GC 1870 -- 75 Fr. 1166o Proof Hamilton - Alexander Alexander Hamilton ( Charles Burt ) Unique 001000 $1,000 GC 1882 Fr. 1218g Hamilton - Alexander
Alexander Hamilton ( G.F.C.
</item 5>

<item 6>
Large denominations of United States currency
This was especially true for gold certificates from 1865 to 1934 . However , for the most part , the introduction of an electronic money system has made large -
scale cash transactions obsolete . When combined with concerns about counterfeiting and the use of cash in unlawful activities such as the illegal drug trade
and money laundering , it is unlikely that the U.S. government will re-issue large denomination currency in the near future , despite the amount of inflation
that has occurred since 1969 ( a $500 bill is now worth less , in real terms , than a $100 bill was worth in 1969 ) . According to the U.S. Department of
Treasury website , `` The present denominations of our currency in production are $1 , $2 , $5 , $10 , $20 , $50 and $100 . The purpose of the United States
currency system is to serve the needs of the public and these denominations meet that goal . Neither the Department of the Treasury nor the Federal Reserve
System has any plans to change the denominations in use today . ''
</item 6>

<item 7>
United States two-dollar bill
Some campaigns encourage people to participate in a hunt for the bills in order to win prizes . History ( edit ) Large - sized notes ( edit ) First $2 bill
issued in 1862 as a Legal Tender Note . Series 1886 $2 Silver Certificate depicting Winfield Scott Hancock Series 1890 featuring James McPherson . This `` Coin
Note '' was used for government purchases of silver bullion from the mining industry . ( approximately 7.4218 × 3.125 in ≅ 189 × 79 mm ) In March 1862 , the
first $2 bill was issued as a Legal Tender Note ( United States Note ) with a portrait of Alexander Hamilton ; the portrait of Hamilton used was a profile view
and is not the same portrait used currently for the $10 bill . The continental congress based on defending the United States , released on June 25 , 1776 ,
began to authorize $2 credit , the circulation of 49,000 copies . Pass two - dollar bill was first used in March 1862 . Between 1966 and 1976 , two - dollar
notes were not printed .
</item 7>

<item 8>
Large denominations of United States currency
The display has since been dismantled and the bills sold to private collectors . Jump up ^ The following types of United States banknotes were not issued in
high denominations and are not included in the list below : Demand notes , Federal Reserve bank notes ( large or small size ) , legal tender ( small size ) ,
silver certificates ( small size ) , National Bank Notes ( small size ) The table sections are sorted by their appearance in the Friedberg reference book . Jump
up ^ Large size notes represent the earlier types or series of U.S. banknotes . Their `` average '' dimension is ​ 7 ⁄ × ​ 3 ⁄ inches ( 187 × 79 mm ) . Small
size notes ( described as such due to their size relative to the earlier large size notes ) are an `` average '' ​ 6 ⁄ × ​ 2 ⁄ ( 156 × 67 mm ) , the size of
modern U.S. currency . `` Each measurement is ± 0.08 inches ( 2 mm ) to account for margins and cutting '' .
</item 8>

<item 9>
Large denominations of United States currency
( 1995 ) . United States Large Size National Bank Notes . Society of Paper Money Collectors , Inc . ISBN 0 - 9648774 - 1 - 4 . Newman , Eric P. ( 2008 ) . The
Early Paper Money of America ( 5 ed . ) . Krause Publications . ISBN 0 - 89689 - 326 - X . Schwartz , John ; Lindquist , Scott ( 2011 ) . Standard Guide to
Small - Size U.S. Paper Money -- 1928 to Date . Krause Publications . ISBN 978 - 1 - 4402 - 1703 - 6 . Retrieved 14 February 2014 . External links ( edit )
Media related to Money of the United States by denomination at Wikimedia Commons Large Denominations from the Bureau of Engraving and Printing U.S. Department
of the Treasury United States currency and coinage Topics Federal Reserve System Federal Reserve Note U.S. dollar U.S.
</item 9>

<item 10>
United States two-dollar bill
dollar U.S. Mint Philadelphia San Francisco Denver West Point Bureau of Engraving and Printing Mutilated currency Current coinage Penny ( 1 ¢ ) Nickel ( 5 ¢ )
Dime ( 10 ¢ ) Quarter ( 25 ¢ ) Half dollar ( 50 ¢ ) Dollar ( $1 ) Bullion coinage America the Beautiful Silver Bullion Coins American Buffalo American Gold
Eagle American Platinum Eagle American Silver Eagle American Palladium Eagle Current paper money $1 $2 $5 $10 $20 $50 $100 See also Bicentennial coinage
Commemoratives Early Commemoratives Modern Commemoratives Confederate dollar Large denominations Obsolete denominations Promotional fake denominations
Counterfeit United States currency Mill Coin production In God We Trust E pluribus unum Annuit cœptis Nicknames Replacement banknote Sales tax token Retrieved
from `` https://en.wikipedia.org/w/index.
</item 10>
=== END ITEM id=a4f61972ece89cb0 ===

=== ITEM id=f490ef9ddc6deacd ===
Gold sentences and facts:
Sentence 0: Dean Mills Reservoir is a small water reservoir to the north of the town of Bolton, Greater Manchester located high on the slopes of Winter Hill.
  Fact 0.0: Dean Mills Reservoir is a small water reservoir.
  Fact 0.1: Dean Mills Reservoir is north of the town of Bolton, Greater Manchester.
  Fact 0.2: Dean Mills Reservoir is located high on the slopes of Winter Hill.
Sentence 1:  It is located on Rivington Moor, Chorley and is 1496 ft high.
  Fact 1.0: Dean Mills Reservoir is located on Rivington Moor, Chorley.
  Fact 1.1: Dean Mills Reservoir is 1496 ft high.

Retrieved items:
<item 1>
Electoral district of Bass
The Electoral district of Bass is an electoral district of the Victorian Legislative Assembly.

 It covers an area of 1,383 sqkm south east of Melbourne, stretching from outer suburban Pakenham through rural areas to the coast at Inverloch and Phillip
Island.

 It includes the towns of Bass, Cape Patterson, Corinella, Cowes, Grantville, Inverloch, Kilcunda, Koo Wee Rup, Lang Lang, Rhyll, San Remo, Ventnor, Wonthaggi,
and part of suburban Pakenham.

 It lies within the Eastern Victoria Region of the upper house, the Legislative Council.
</item 1>

<item 2>
Alpine National Park
The Alpine National Park is a national park located in the Central Highlands and Alpine regions of Victoria, Australia.

 The 646000 ha national park is located northeast of Melbourne.

 It is the largest National Park in Victoria, and covers much of the higher areas of the Great Dividing Range in Victoria, including Victoria's highest point,
Mount Bogong at 1986 m and the associated subalpine woodland and grassland of the Bogong High Plains.

 The park's north-eastern boundary is along the border with New South Wales, where it abuts the Kosciuszko National Park.

 On 7 November 2008 the Alpine National Park was added to the Australian National Heritage List as one of eleven areas constituting the Australian Alps National
Parks and Reserves.
</item 2>

<item 3>
Collins Ferry Historic District
The Collins Ferry Historic District encompasses two historic farmsteads, as well as a mill and ferry site on the Staunton River in rural northern Halifax
County, Virginia, west of Brookneal.

 The district covers 768 acre , extending south from the river roughly to Bull Creek Road, and westward from the mouth of Buffalo Creek, which roughly bisects
the district.

 The Collins Farm, which is located at the end of McKeever's Trail, includes one of Halifax County's best-preserved Federal style plantation houses, built c.
1810 and located on a bluff overlooking the creek.

 The Collins Farm includes 19th century farm outbuildings, the family cemetery, a mill site along the river, and the site where stones for the mill's
construction and grinding stones were quarried.

 The Hubbard Farm is located south and east of the Collins Farm, and is accessed via a private drive that forms part of the historic road leading to Collins
Ferry.

 Hubbard Farm includes a Greek Revival farmhouse built in 1856, and also includes 19th century outbuildings, a family cemetery, and the remains of a slave
quarters.
</item 3>

<item 4>
Crystal Lake (Gilmanton, New Hampshire)
Crystal Lake is a 455 acre water body located in Belknap County in the Lakes Region of central New Hampshire, United States, in the town of Gilmanton.

 Crystal Lake is at the head of the Suncook River watershed.

 Water flows into Crystal Lake from the Belknap Range through Manning and Sunset lakes to the north.

 Water from Manning Lake enters Crystal Lake via Nelson Brook.

 Other waterways flowing into Crystal Lake include Wasson Brook and Mill Brook.

 Water flows out of a dam from the southern end of Crystal Lake via the Suncook Lakes and Suncook River to the Merrimack River.

 Shoreline development along Crystal Lake consists primarily of summer cottages, with a few year-round residents.

 Belknap Mountain and Mount Major can be seen from the shoreline.
</item 4>

<item 5>
Taylors Mills, New Jersey
Taylors Mills is an unincorporated community located within Manalapan Township in Monmouth County, New Jersey, United States.

 The main road that runs through the area is named for the community, Taylors Mills Road.
</item 5>

<item 6>
Clayton Brook
Clayton Brook is a large residential estate in Lancashire, between the city of Preston and the town of Chorley.

 It forms part of the Clayton-le-Woods civil parish, and is in the Clayton-le-Woods North ward of the borough of Chorley.

 Lying next to the industrial estate of Walton Summit, one-time terminus of a branch of the Lancaster Canal, it also neighbours Clayton Green, Hoghton and
Brindle, and is not far from the small town of Bamber Bridge.

 Clayton Brook Village as it is often termed, is bounded by the A6 road and the M61 and M65 motorways, and is conveniently near the M6 motorway.
</item 6>

<item 7>
Moel y Gydros
Moel y Gydros (English: Bare Hill of Gydros ) is a hill located just outside the Snowdonia National Park on the Gwynedd / Conwy border in North Wales.

 The B4501, Frongoch to Cerrigydrudion road skirts the hills lower slopes.
</item 7>

<item 8>
Winter Hill (North West England)
Winter Hill is a hill on the border of the boroughs of Chorley, Blackburn with Darwen and Bolton, in North West England.

 It is located on Rivington Moor, Chorley and is 1496 ft high.

 Part of the West Pennine Moors, it is a popular walking area, and has been the site of mining activity, aeroplane disasters and murders.
</item 8>

<item 9>
Dylewska Góra
Dylewska Góra (German: "Kernsdorfer Höhe" ) is a hill located in northeastern Poland, south of the town of Ostróda, in the Warmian-Masurian Voivodeship.

 With elevation of 312 metres above sea level, it is one of the highest points of northern and central Poland.

 Dylewska Góra is a morainic hill, with its eastern and northern slopes covered by beech forest.

 On top there is a TV tower, as well as a 37-metre-high observation tower, which provides views of area up to 50 kilometres away.
</item 9>

<item 10>
Springfield Park (Wigan)
Springfield Park was a multi-purpose stadium in Wigan, Greater Manchester.

 It was the home ground of Wigan Athletic F.C. until the club moved to the new JJB Stadium (now DW Stadium) after the 1998–99 season.

 At its largest, the stadium held 40,000.

 In its 102-year existence the ground only saw 32 years as a Football League venue, 11 years for Wigan Borough F.C. and 21 years for Wigan Athletic FC, before
it was demolished to make way for a housing estate in 1999.
</item 10>

<item 11>
Toorourrong Reservoir
Toorourrong Reservoir is a small water supply reservoir located on the southern slopes of the Great Dividing Range approximately 40 km north of Melbourne,
Victoria, Australia.

 The reservoir is formed by the Toorourrong Dam across the Plenty River, and an interbasin transfer.

 The dam is operated by Melbourne Water and the reservoir forms part of the Melbourne water supply system.

 Water from the Toorourrong Reservoir flows by aqueduct to the Yan Yean Reservoir.
</item 11>

<item 12>
Fisher Hill Reservoir
The Fisher Hill Reservoir and Gatehouse are a historic element of the public water supply for the Greater Boston area.

 The reservoir was located on Fisher Road between Hyslop and Channing Roads in Brookline, Massachusetts, and is now the site of Fisher Hill Reservoir Park.

 It was built in 1886-87 as an early component of the Boston Water Board's expansion of its high service system.

 The gatehouse may have been designed by Arthur Vinal, who also designed the high pumping station at Chestnut Hill Reservoir.

 It is a two-story Richardsonian Romanesque structure, with its first floor finished in stone and its second in brick.

 Brownstone trim is used on the windows and corner quoins, and the voussoirs which form the arches on the first floor.

 There are pipes to the reservoir and down to Chestnut Hill, and gates for controlling access to local the distribution network.

 The building was taken out of service in the 1950s.
</item 12>

<item 13>
Eagle Street College
The Eagle Street College was an informal literary society established in 1885 at the home of James William Wallace in Eagle Street, Bolton, to read and discuss
literary works, particularly the poetry of Walt Whitman, (1819–91).

 The group subsequently became known as the Bolton Whitman Fellowship or Whitmanites.

 Its founder members were Wallace, Dr John Johnston and Fred Wild.

 The group held an annual 'Whitman Day' celebration around the 31 May which was the poet's birthday.
</item 13>

<item 14>
Milford High School (Massachusetts)
Milford High School (also known as MHS) is the secondary school for the district of Milford, Massachusetts, Milford Public Schools.

 It is one choice for Milford students to attend high school.

 Another is Blackstone Valley Regional Vocational Technical High School.

 The principal is Mr. Joshua Otlin.

 The assistant principals are Ms. Sissela Tucker (House A) and Mr. Richard Piergustavo (House B).
</item 14>

<item 15>
Arnold Mills Historic District
Arnold Mills Historic District is a historic district encompassing a modest 19th-century mill village in eastern Cumberland, Rhode Island.

 The district lies along the Nate Whipple Highway (Rhode Island Route 120) and Sneech Pond Road, south of the Arnold Mills Reservoir.

 Sneech Pond Road was formerly the major east-west highway through the area prior to the construction of the Nate Whipple Highway in the 1960s.

 The Arnold Mills village is in part bisected by Abbott Run, the stream which serves as the outlet of the reservoir; Sneech Pond Road crosses the run on an
early 20th-century steel Pratt pony truss, now closed to vehicular traffic.

 The houses along this road generally date from the late 18th to mid-19th century, and mainly reflect Federal and Greek Revival styling.

 The most prominent structure in the district is the Arnold Mills United Methodist Church, located at the western end of the district on Nate Whipple Highway;
it was built 1825-27 and remodeled in 1846.
</item 15>

<item 16>
Lakes Region (New Hampshire)
The Lakes Region of New Hampshire is the mid-state region surrounding Lake Winnipesaukee, Winnisquam Lake, Squam Lake, and Newfound Lake.

 The area comprises all of Belknap County, the southern portion of Carroll County, the eastern portion of Grafton County, and the northern portions of Strafford
County and Merrimack County.

 The largest municipality is the city of Laconia.
</item 16>

<item 17>
Oakland Mills, New Jersey
Oakland Mills is an unincorporated community located within Manalapan Township in Monmouth County, New Jersey, United States.

 The area is named for Oakland Mill, a mill along the Manalapan Brook operated by the Boo family.

 Some areas within the Manalapan Brook valley and surround forestland are preserved while the remainder of the area surrounding Oakland Mills has since been
developed into housing developments.
</item 17>

<item 18>
Daniel Mills (biologist)
Daniel Simon Mills, FRCVS (born 21 Aug 1966) is an English biologist and the UK's first Professor of Veterinary Behavioural Medicine based at the University of
Lincoln, United Kingdom.

 He attended St Edmund's College, Ware before studying at the University of Bristol where he received his BVSc degree and completed his Ph.D. degree in animal
behaviour from De Montfort University.

 After some time spent in general practice, he became a Lecturer, Senior Lecturer and Principal Lecturer in animal behaviour at De Montfort University, and
subsequently the University of Lincoln, where he has been Head of the Department of Biological Sciences.

 His research has focused on the assessment of emotion in companion animals and the use of semiochemicals to manage their problem behaviour (pheromonatherapy).
</item 18>

<item 19>
Minster Pool
Minster Pool is a reservoir located between Bird Street and Dam Street in the heart of the city of Lichfield, Staffordshire in the United Kingdom.

 The pool lies directly south of Lichfield Cathedral and historically has been important to the defence of the Cathedral Close.

 The pool was originally formed in the 11th century when a boggy stream was dammed at its eastern end to drive a mill on Dam Street.

 The pool was used as a mill pond and fishery until 1856 when the mill was demolished; it has since been retained for public amenity.
</item 19>

<item 20>
Dean Mills Reservoir
Dean Mills Reservoir is a small water reservoir to the north of the town of Bolton, Greater Manchester located high on the slopes of Winter Hill.
</item 20>
=== END ITEM id=f490ef9ddc6deacd ===
