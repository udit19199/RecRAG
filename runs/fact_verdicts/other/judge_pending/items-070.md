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

=== ITEM id=02a8578edef8f4b1 ===
Gold sentences and facts:
Sentence 0: Arthur `` The President '' Flanders -- An inmate on death row , convicted of killing his father in an insurance - fraud scheme . His sentence is commuted to life imprisonment , but he is later murdered by an unknown inmate in the prison laundry . Arlen `` The Chief '' Bitterbuck -- A Washita Cherokee death - row inmate , convicted of killing a man in a drunken brawl over a pair of boots . His execution is the first of three mentioned in Paul 's story . Janice Edgecombe -- Paul Edgecombe 's wife . Dies in a bus accident on the way to her grandchild 's graduation in 1956 . Hal Moores -- The warden at Cold Mountain Penitentiary . Melinda Moores -- Warden Moores 's wife , who is dying of a brain tumor and is cured by John Coffey . She eventually dies of a heart attack ten years later . Curtis Anderson -- The assistant warden . Dean Stanton -- A guard on E Block who is strangled and nearly killed by William Wharton . A father of young children , he takes no part in the taking of John Coffey to Melinda Moores due to the risk of losing his job . He applies for relocation to C Block after John Coffey 's death , where he is murdered by an inmate 4 months later . Harry Terwilliger -- One of the main guards on E Block along with his friends Paul Edgecombe , Brutus Howell and Dean Stanton . He eventually dies of cancer , long after John Coffey 's execution . Bill Dodge -- A `` floater '' guard on E Block ( not permanently assigned there ) . Jack Van Hay -- A guard who is part of the execution team . He operates the switch room . Toot - Toot -- A trustee who stands in for the condemned during execution rehearsals and sells snacks to prisoners and guards . Burt Hammersmith -- A reporter who wrote on the Detterick twins ' murders and John Coffey 's trial . Despite believing himself to be an `` Enlightenment '' man , he displays prejudice in his stance on `` Negroes '' and tries to convince Paul of John Coffey 's guilt . Elaine Connelly -- A friend of Paul in the present - day nursing home where he tells his story . She is later revealed to be the grandmother of the Speaker of the Georgia House of Representatives , using this position to scare Brad Dolan from harassing Paul . Homer Cribus -- The Sheriff of Trapingus County , where the murders of the Detterick twins took place . Despite playing no part in apprehending John Coffey , he later shows up at the execution . An outspoken Baptist with strong racial prejudice and immensely overweight , he later succumbs to a heart attack while having sex with a 17 - year - old African American in his office . Rob McGee -- The Deputy Sheriff of Trapingus County , who led the search party which found John Coffey . While displaying strong doubt about Coffey 's guilt after being shown signs of innocence by Paul Edgecombe , he is still powerless to call for an appeal as he is subordinate to Sheriff Cribus , whom he allegedly hopes to succeed . Brad Dolan -- A malicious nursing home employee who harasses Paul Edgecombe . Paul strongly compares him to Percy Wetmore , and several times mistakes him for Percy , despite the latter dying in 1965 . Kathe and Cora Detterick -- The two young girls whom John Coffey was convicted of raping and murdering . Killed by William Wharton . Klaus and Marjorie Detterick -- The parents of Kathe and Cora .
  Fact 0.0: Arthur 'The President' Flanders is an inmate on death row.
  Fact 0.1: Arthur Flanders was convicted of killing his father in an insurance-fraud scheme.
  Fact 0.2: Arthur Flanders's sentence was commuted to life imprisonment.
  Fact 0.3: Arthur Flanders was later murdered by an unknown inmate.
  Fact 0.4: Arthur Flanders was murdered in the prison laundry.
  Fact 0.5: Arlen 'The Chief' Bitterbuck is a Washita Cherokee death-row inmate.
  Fact 0.6: Arlen Bitterbuck was convicted of killing a man in a drunken brawl over a pair of boots.
  Fact 0.7: Arlen Bitterbuck's execution is the first of three mentioned in Paul's story.
  Fact 0.8: Janice Edgecombe is Paul Edgecombe's wife.
  Fact 0.9: Janice Edgecombe dies in a bus accident on the way to her grandchild's graduation.
  Fact 0.10: Janice Edgecombe's death occurred in 1956.
  Fact 0.11: Hal Moores is the warden at Cold Mountain Penitentiary.
  Fact 0.12: Melinda Moores is Warden Moores's wife.
  Fact 0.13: Melinda Moores is dying of a brain tumor.
  Fact 0.14: John Coffey cures Melinda Moores of the brain tumor.
  Fact 0.15: Melinda Moores dies of a heart attack ten years later.
  Fact 0.16: Curtis Anderson is the assistant warden.
  Fact 0.17: Dean Stanton is a guard on E Block.
  Fact 0.18: William Wharton strangles Dean Stanton and nearly kills him.
  Fact 0.19: Dean Stanton is a father of young children.
  Fact 0.20: Dean Stanton takes no part in taking John Coffey to Melinda Moores due to the risk of losing his job.
  Fact 0.21: Dean Stanton applies for relocation to C Block after John Coffey's death.
  Fact 0.22: Dean Stanton is murdered by an inmate on C Block 4 months later.
  Fact 0.23: Harry Terwilliger is one of the main guards on E Block.
  Fact 0.24: Harry Terwilliger is friends with Paul Edgecombe, Brutus Howell, and Dean Stanton.
  Fact 0.25: Harry Terwilliger dies of cancer.
  Fact 0.26: Harry Terwilliger's death came long after John Coffey's execution.
  Fact 0.27: Bill Dodge is a 'floater' guard on E Block.
  Fact 0.28: Bill Dodge is not permanently assigned to E Block.
  Fact 0.29: Jack Van Hay is a guard who is part of the execution team.
  Fact 0.30: Jack Van Hay operates the switch room.
  Fact 0.31: Toot-Toot is a trustee.
  Fact 0.32: Toot-Toot stands in for the condemned during execution rehearsals.
  Fact 0.33: Toot-Toot sells snacks to prisoners and guards.
  Fact 0.34: Burt Hammersmith is a reporter.
  Fact 0.35: Burt Hammersmith wrote on the Detterick twins' murders.
  Fact 0.36: Burt Hammersmith wrote on John Coffey's trial.
  Fact 0.37: Burt Hammersmith believes himself to be an 'Enlightenment' man.
  Fact 0.38: Burt Hammersmith displays prejudice in his stance on 'Negroes'.
  Fact 0.39: Burt Hammersmith tries to convince Paul Edgecombe of John Coffey's guilt.
  Fact 0.40: Elaine Connelly is a friend of Paul Edgecombe in the present-day nursing home where he tells his story.
  Fact 0.41: Elaine Connelly is later revealed to be the grandmother of the Speaker of the Georgia House of Representatives.
  Fact 0.42: Elaine Connelly uses this position to scare Brad Dolan from harassing Paul.
  Fact 0.43: Homer Cribus is the Sheriff of Trapingus County.
  Fact 0.44: The Detterick twins' murders took place in Trapingus County.
  Fact 0.45: Homer Cribus played no part in apprehending John Coffey.
  Fact 0.46: Homer Cribus later shows up at the execution.
  Fact 0.47: Homer Cribus is an outspoken Baptist.
  Fact 0.48: Homer Cribus has strong racial prejudice.
  Fact 0.49: Homer Cribus is immensely overweight.
  Fact 0.50: Homer Cribus later succumbs to a heart attack while having sex with a 17-year-old African American in his office.
  Fact 0.51: Rob McGee is the Deputy Sheriff of Trapingus County.
  Fact 0.52: Rob McGee led the search party which found John Coffey.
  Fact 0.53: Rob McGee displays strong doubt about Coffey's guilt after being shown signs of innocence by Paul Edgecombe.
  Fact 0.54: Rob McGee is powerless to call for an appeal.
  Fact 0.55: Rob McGee is subordinate to Sheriff Cribus.
  Fact 0.56: Rob McGee allegedly hopes to succeed Sheriff Cribus.
  Fact 0.57: Brad Dolan is a malicious nursing home employee.
  Fact 0.58: Brad Dolan harasses Paul Edgecombe.
  Fact 0.59: Paul Edgecombe strongly compares Brad Dolan to Percy Wetmore.
  Fact 0.60: Paul Edgecombe several times mistakes Brad Dolan for Percy Wetmore.
  Fact 0.61: Percy Wetmore died in 1965.
  Fact 0.62: Kathe Detterick and Cora Detterick are two young girls.
  Fact 0.63: John Coffey was convicted of raping and murdering Kathe and Cora Detterick.
  Fact 0.64: William Wharton killed Kathe and Cora Detterick.
  Fact 0.65: Klaus Detterick and Marjorie Detterick are the parents of Kathe and Cora Detterick.
Sentence 1: Toot - Toot -- A trustee who stands in for the condemned during execution rehearsals and sells snacks to prisoners and guards .
  Fact 1.0: Toot-Toot is a trustee.
  Fact 1.1: Toot-Toot stands in for the condemned during execution rehearsals.
  Fact 1.2: Toot-Toot sells snacks to prisoners and guards.

Retrieved items:
<item 1>
The Green Mile (novel)
wikipedia.org/w/index.php?title=The_Green_Mile_(novel)&oldid=817207928 '' Categories : 1996 American novels American magic realism novels American novels
adapted into films Novels by Stephen King Novels first published in serial form Novels set in the 1930s Novels set in the 1990s Rape in fiction Great Depression
novels Hidden categories : Articles needing additional references from October 2009 All articles needing additional references Pages to import images to
Wikidata Talk Contents About Wikipedia Wikiquote Български Čeština Deutsch Eesti Español Français Italiano עברית Lietuvių Magyar Nederlands नेपाली 日本 語 Polski
Português Română Русский Suomi Svenska Türkçe Українська 中文 Edit links This page was last edited on 26 December 2017 , at 22 : 19 . Text is available under the
Creative Commons Attribution - ShareAlike License ; additional terms may apply .
</item 1>

<item 2>
The Green Mile (novel)
This year marks the arrival of John Coffey , a 6 ft 8 in powerfully built black man who has been convicted of raping and murdering two small white girls .
During his time on the Mile , John interacts with fellow prisoners Eduard `` Del '' Delacroix , a Cajun arsonist , rapist , and murderer , and William Wharton (
`` Billy the Kid '' to himself , `` Wild Bill '' to the guards ) , a wild - acting and dangerous multiple murderer who is determined to make as much trouble as
he can before he is executed . Other inhabitants include Arlen Bitterbuck , a Native American convicted of killing a man in a fight over a pair of boots ( also
the first character to die in the electric chair ) ; Arthur Flanders , a real estate executive who killed his father to perpetrate insurance fraud , and whose
sentence is eventually commuted to life imprisonment ( while serving his sentence , he is killed by another inmate in the laundry room ) ; and Mr. Jingles , a
mouse , to whom Del teaches various tricks . Paul and the other guards are irritated throughout the book by Percy Wetmore , a sadistic guard who enjoys
antagonizing the prisoners .
</item 2>

<item 3>
The Green Mile (novel)
Paul is unsure how to help John , but John tells him not to worry , as he is ready to die anyway , wanting to escape the cruelty of the world . John 's
execution is the last one in which Paul participates . He introduces Mr. Jingles to Elaine just before the mouse dies , having lived 64 years past these events
, and explains that those healed by John gained an unnaturally long lifespan . Elaine dies shortly after , never learning how Paul 's wife died in his arms
immediately after they suffered a bus accident , and that he then saw John Coffey 's ghost watching him from an overpass . Paul seems to be all alone , now 104
years old , and wondering how much longer he will live . Characters ( edit ) Paul Edgecombe -- The protagonist and narrator of the book and the death - row
supervisor at Cold Mountain Penitentiary . He is 40 years old when the main bulk of the story takes place , in 1932 . He is a caring man and takes excellent
care of the men on his block , avoiding conflict and keeping the peace whenever possible .
</item 3>

<item 4>
List of Tom and Jerry characters
( as a ticking time bomb set by Tom ) . Toots ( edit ) Toots is the name given to three different characters that have appeared infrequently . The first of
these is a fluffy beige cat who appears in Puss n ' Toots and The Mouse Comes to Dinner , the latter being her only speaking role . She also has a cameo in
Smitten Kitten . This version of Toots also appeared in some 1940s Tom and Jerry comics . Toots is also a different cat by the same name who appears in The Zoot
Cat and in the Tom and Jerry Tales episode `` Kitty Cat Blues . '' She has occasionally and erroneously been referred to as `` Sheikie , '' but this is actually
Tom 's nickname , as seen on a gift card in the cartoon . Finally Toots is the name of a mouse who serves as Jerry 's love interest in Blue Cat Blues . King of
France ( edit ) In some of the mouseketeer series of cartoons , Tom serves the king of France . This is an obvious reference to Louis XVI of France , who is
shown as an extremely short - tempered and cruel monarch .
</item 4>

<item 5>
The Green Mile (novel)
The Green Mile ( novel ) - wikipedia The Green Mile ( novel ) Jump to : navigation , search This article needs additional citations for verification . Please
help improve this article by adding citations to reliable sources . Unsourced material may be challenged and removed . ( October 2009 ) ( Learn how and when to
remove this template message ) The Green Mile Cover of the first volume in the series , released March 28 , 1996 Author Stephen King Country United States
Language English Genre Dark Fantasy , Southern Gothic , Magic Realism Publisher Signet Books Publication date March -- August 1996 Media type Print ( Paperback
) The Green Mile is a 1996 serial novel written by Stephen King . It tells the story of death row supervisor Paul Edgecombe 's encounter with John Coffey , an
unusual inmate who displays inexplicable healing and empathetic abilities . The serial novel was originally released in six volumes before being republished as
a single volume work . The book is an example of magical realism .
</item 5>

<item 6>
The Green Mile (novel)
Even at the end , during his execution , he asks Paul Edgecombe not to put on the traditional black silk mask used to block the view of the prisoner 's face
because he fears the dark . Coffey is described as `` knowing his own name and not much else '' and lacks the capability to do so much as tie a simple knot .
However , he is convicted of luring the girls away from their home , disposing of the watchdog , carefully planning and using abilities he would otherwise not
be expected to have . He is the calmest and mildest prisoner the guards have ever seen , despite his hulking form . He turns out to be innocent of what he is
accused of , but chooses to die anyway . Percy Wetmore -- He is a young and sadistic guard . He is disliked by Paul and the other guards because of his ways ,
but they can not do anything about it because he is the nephew of the governor 's wife . He is very homophobic and attacks Eduard Delacroix for allegedly
touching him , although it was an accident caused by Del stumbling out of the prison truck .
</item 6>

<item 7>
The Green Mile (novel)
The setting is changed from 1932 to 1935 in order to include the film Top Hat , which does n't appear in the book . References ( edit ) Jump up ^ `` The Green
Mile by Stephen King '' . Subterranean Press . Jump up ^ `` The Green Mile by Stephen King '' . Subterranean Press . ISBN 9781439182789 . Jump up ^ Page 482 : '
She died -- of a heart attack , not a brain tumor -- ten or eleven years later ' Jump up ^ `` Past Stoker Nominees & Winners : 1996 Bram Stoker Award Nominees &
Winners '' . Horror Writers Association . Jump up ^ `` Bibliography : The Green Mile '' . isfdb.org . Retrieved 2014 - 04 - 11 . Jump up ^ `` BBC -- The Big
Read '' . BBC . April 2003 ,
</item 7>

<item 8>
The Green Mile (novel)
Volume list ( edit ) Title Date Length ISBN The Two Dead Girls March 28 , 1996 92 pp ISBN 978 - 0451190499 The Mouse on the Mile April 25 , 1996 96 pp ISBN 978
- 0451190529 Coffey 's Hands May 30 , 1996 96 pp ISBN 978 - 0451190543 The Bad Death of Eduard Delacroix June 27 , 1996 96 pp ISBN 978 - 0451190550 Night
Journey July 25 , 1996 96 pp ISBN 978 - 0451190567 Coffey on the Mile August 29 , 1996 144 pp ISBN 978 - 0451190574 Plot ( edit ) A first - person narrative
told by Paul Edgecombe , the novel switches between Paul as an old man in the Georgia Pines nursing home sharing his story with fellow resident Elaine Connelly
in 1996 , and his time in 1932 as the block supervisor of the Cold Mountain Penitentiary death row , nicknamed `` The Green Mile '' for the color of the floor
's linoleum .
</item 8>

<item 9>
The Green Mile (novel)
Curtis Anderson -- The assistant warden . Dean Stanton -- A guard on E Block who is strangled and nearly killed by William Wharton . A father of young children
, he takes no part in the taking of John Coffey to Melinda Moores due to the risk of losing his job . He applies for relocation to C Block after John Coffey 's
death , where he is murdered by an inmate 4 months later . Harry Terwilliger -- One of the main guards on E Block along with his friends Paul Edgecombe , Brutus
Howell and Dean Stanton . He eventually dies of cancer , long after John Coffey 's execution . Bill Dodge -- A `` floater '' guard on E Block ( not permanently
assigned there ) . Jack Van Hay -- A guard who is part of the execution team . He operates the switch room . Toot - Toot -- A trustee who stands in for the
condemned during execution rehearsals and sells snacks to prisoners and guards . Burt Hammersmith -- A reporter who wrote on the Detterick twins ' murders and
John Coffey 's trial .
</item 9>

<item 10>
The Green Mile (novel)
He is later attacked by `` Wild Bill '' Wharton , consequently wets himself , and is teased by Delacroix for it . In retaliation , Percy deliberately sabotages
Delacroix 's execution . At the end of the story he is sent to the Briar Ridge mental institution , originally considered for a job but now as a patient , after
Coffey transferred Melinda 's disease to him which caused him to kill William Wharton . He eventually lives through a hospital fire and dies in 1965 . William
`` Wild Bill '' Wharton -- The antagonist of the story . He is on death row for various crimes . He does not like the nickname `` Wild Bill '' but prefers to be
called `` Billy the Kid '' , a name which he has tattooed on his forearm . When he first arrives he manages to convince the guards that he is in a drugged
stupor , only to attack and attempt to strangle to death Dean Stanton when they reach E Block . He continues to wreak havoc on the Mile and plays tricks such as
urinating on the guards , amongst other things . He is punished by being placed in solitary confinement , but never seems to learn his lesson .
</item 10>

<item 11>
The Green Mile (novel)
One night , the guards drug Wharton , then put a straitjacket on Percy and lock him in the padded restraint room so that they can smuggle John out of the prison
and take him to the home of Warden Hal Moores . Hal 's wife Melinda has an inoperable brain tumor , which John cures . When they return to the Mile , John
passes the `` disease '' from Melinda into Percy , causing him to go mad and shoot Wharton to death before falling into a catatonic state from which he never
recovers . Percy is committed to Briar Ridge . Paul 's long - simmering suspicions that John is innocent are proven right when he discovers that it was actually
William Wharton who raped and killed the twin sisters and that John was trying to revive them . Later John tells Paul what he saw when Wharton grabbed his arm
one time , how Wharton had coerced the sisters to be silent by threatening to kill one if the other made a noise , using their love for each other .
</item 11>

<item 12>
The Green Mile (novel)
The book is an example of magical realism . Contents ( hide ) 1 Publication history 1.1 Volume list 2 Plot 3 Characters 3.1 Other characters 4 Reception 5 Film
adaptation 6 References Publication history ( edit ) The Green Mile was first published in six low - priced paperback volumes . The first , subtitled The Two
Dead Girls was published on March 28 , 1996 , with new volumes following monthly until the final volume , Coffey on the Mile , was released on August 29 , 1996
. The novel was republished as a single paperback volume on May 5 , 1997 . On October 3 , 2000 , the book was published in its first hardcover edition ( ISBN
978 - 0743210898 ) .
</item 12>

<item 13>
The Green Mile (novel)
The other guards have to be civil to him despite their dislike of him because he is the nephew of the Governor 's wife . When Percy is offered a position at the
nearby Briar Ridge psychiatric hospital as a secretary , Paul thinks they are finally rid of him . However , Percy refuses to leave until he is allowed to
supervise an execution , so Paul hesitantly allows him to run Del 's . Percy deliberately avoids soaking a sponge in brine that is supposed to be tucked inside
the electrode cap to ensure a quick death in the electric chair . When the switch is thrown , the current causes Del to catch fire in the chair and suffer a
prolonged , agonizing demise . Over time , Paul realizes that John possesses inexplicable healing abilities , which he uses to cure Paul 's urinary tract
infection and revive Mr. Jingles after Percy stomps on him . Simple - minded and shy , John is very empathic and sensitive to the thoughts and feelings of
others around him .
</item 13>

<item 14>
The Green Mile (novel)
He is punished by being placed in solitary confinement , but never seems to learn his lesson . As John Coffey is being smuggled to Hal Moores 's house , Wild
Bill grabs his arm and Coffey sees that he actually committed the murders Coffey was accused of . Therefore , Coffey gives Percy the `` sickness '' he took from
the warden 's wife , causing him to kill Wharton . Eduard `` Del '' Delacroix -- He is a Cajun prisoner with a fairly slow grasp of the English language . He is
incarcerated for multiple deaths due to a fire he started while trying to cover up his rape and murder of a young girl . While on the Mile , Del befriends a
mouse named Mr. Jingles , who becomes his best friend in his last days on death row . Percy , his enemy , sabotages his execution , causing Del to die in a slow
, gruesome death in the electric chair . Mr. Jingles ( nicknamed `` Steamboat Willie '' ) -- An unusually intelligent mouse who enjoys eating peppermint sweets
. He becomes a friend to Eduard Delacroix in the few days before the man is executed .
</item 14>

<item 15>
The Green Mile (novel)
He is resurrected by John Coffey after being stomped on by Percy Wetmore . This gives him increased longevity and he finally dies 64 years later . Other
characters ( edit ) Arthur `` The President '' Flanders -- An inmate on death row , convicted of killing his father in an insurance - fraud scheme . His
sentence is commuted to life imprisonment , but he is later murdered by an unknown inmate in the prison laundry . Arlen `` The Chief '' Bitterbuck -- A Washita
Cherokee death - row inmate , convicted of killing a man in a drunken brawl over a pair of boots . His execution is the first of three mentioned in Paul 's
story . Janice Edgecombe -- Paul Edgecombe 's wife . Dies in a bus accident on the way to her grandchild 's graduation in 1956 . Hal Moores -- The warden at
Cold Mountain Penitentiary . Melinda Moores -- Warden Moores 's wife , who is dying of a brain tumor and is cured by John Coffey . She eventually dies of a
heart attack ten years later . Curtis Anderson -- The assistant warden .
</item 15>

<item 16>
The Green Mile (novel)
He is the first character to discover John Coffey 's amazing abilities , when the prisoner cures his urinary tract infection . It is also his idea to take
Coffey to try to cure Melinda , Warden Hal Moores ' wife , of her brain tumor . He transferred to Boy 's Correctional with Brutus Howell shortly after Coffey 's
execution . Brutus `` Brutal '' Howell -- He is second in command on the Green Mile and Paul 's best friend . He is a tall , imposing man but not violent at all
unless necessary . His nickname of `` Brutal '' is intended as irony . A former football tackle who had gone on to play at Louisiana State University ( LSU ) in
his youth , he eventually suffers a fatal heart attack at home , in his fifties , about twenty - five years after Coffey 's execution . John Coffey -- He is a
massive black man ( 6 ft 8 in tall ) , on death row for the alleged rape and murder of two young girls . He is very quiet and prefers to keep to himself , weeps
almost constantly , and is afraid of the dark .
</item 16>

<item 17>
The Green Mile (novel)
Text is available under the Creative Commons Attribution - ShareAlike License ; additional terms may apply . By using this site , you agree to the Terms of Use
and Privacy Policy . Wikipedia ® is a registered trademark of the Wikimedia Foundation , Inc. , a non-profit organization . About Wikipedia
</item 17>

<item 18>
The Green Mile (novel)
Brad Dolan -- A malicious nursing home employee who harasses Paul Edgecombe . Paul strongly compares him to Percy Wetmore , and several times mistakes him for
Percy , despite the latter dying in 1965 . Kathe and Cora Detterick -- The two young girls whom John Coffey was convicted of raping and murdering . Killed by
William Wharton . Klaus and Marjorie Detterick -- The parents of Kathe and Cora . Reception ( edit ) The Green Mile won the Bram Stoker Award for Best Novel in
1996 . In 1997 , The Green Mile was nominated as Best Novel for the British Fantasy Award and the Locus Award . In 2003 the book was listed on the BBC 's The
Big Read poll of the UK 's `` best - loved novel . '' Film adaptation ( edit ) Main article : The Green Mile ( film ) Frank Darabont adapted the novel into a
screenplay for a feature film of the same name . Released in 1999 , the film was directed by Darabont and starred Tom Hanks as Paul Edgecombe and Michael Clarke
Duncan as John Coffey .
</item 18>

<item 19>
The Green Mile (novel)
Despite believing himself to be an `` Enlightenment '' man , he displays prejudice in his stance on `` Negroes '' and tries to convince Paul of John Coffey 's
guilt . Elaine Connelly -- A friend of Paul in the present - day nursing home where he tells his story . She is later revealed to be the grandmother of the
Speaker of the Georgia House of Representatives , using this position to scare Brad Dolan from harassing Paul . Homer Cribus -- The Sheriff of Trapingus County
, where the murders of the Detterick twins took place . Despite playing no part in apprehending John Coffey , he later shows up at the execution . An outspoken
Baptist with strong racial prejudice and immensely overweight , he later succumbs to a heart attack while having sex with a 17 - year - old African American in
his office . Rob McGee -- The Deputy Sheriff of Trapingus County , who led the search party which found John Coffey . While displaying strong doubt about Coffey
's guilt after being shown signs of innocence by Paul Edgecombe , he is still powerless to call for an appeal as he is subordinate to Sheriff Cribus , whom he
allegedly hopes to succeed .
</item 19>

<item 20>
The Green Mile (novel)
Jump up ^ `` BBC -- The Big Read '' . BBC . April 2003 , Retrieved 24 August 2017 Stephen King Bibliography Short fiction Unpublished and uncollected Awards and
nominations Novels Carrie ( 1974 ) ' Salem 's Lot ( 1975 ) The Shining ( 1977 ) The Stand ( 1978 ) The Dead Zone ( 1979 ) Firestarter ( 1980 ) Cujo ( 1981 )
Christine ( 1983 ) Pet Sematary ( 1983 ) Cycle of the Werewolf ( 1983 ) The Talisman ( 1984 ) It ( 1986 ) The Eyes of the Dragon ( 1987 ) Misery ( 1987 ) The
Tommyknockers ( 1987 ) The Dark Half ( 1989 ) Needful Things ( 1991 ) Gerald 's Game ( 1992 ) Dolores Claiborne ( 1992 ) Insomnia ( 1994 ) Rose Madder ( 1995 )
The Green Mile ( 1996 ) Desperation ( 1996 ) Bag of Bones ( 1998 ) The Girl Who Loved Tom Gordon ( 1999 ) The Plant ( 2000 ;
</item 20>
=== END ITEM id=02a8578edef8f4b1 ===

=== ITEM id=7126ae65c3052e40 ===
Gold sentences and facts:
Sentence 0: When leaving work in Idaho 's Snake River Valley , Billy Colman sees a pack of dogs attacking a stray coonhound . He takes the stray home to feed it . Once it has rested , Billy sets it free , knowing that it will return home .
  Fact 0.0: Billy Colman leaves work in Idaho's Snake River Valley.
  Fact 0.1: Billy Colman sees a pack of dogs attacking a stray coonhound.
  Fact 0.2: Billy Colman takes the stray coonhound home to feed it.
  Fact 0.3: After the coonhound has rested, Billy Colman sets it free.
  Fact 0.4: Billy Colman knows that the coonhound will return home.

Retrieved items:
<item 1>
John Boy and Billy
Jump up ^ http://www.thebigshow.com/aa_links/miscellaneous.php Jump up ^ On the Grove Park Inn Calendar of Events External links ( edit ) Official Website
Robert D. Raiford on IMDb Jeff Pillars on IMDb MusicBrainz : a5ec6ea7 - 1636 - 43c4 - bcae - 950bb014a242 Retrieved from ``
https://en.wikipedia.org/w/index.php?title=John_Boy_and_Billy&oldid=838302859 '' Categories : American comedy radio programs 1986 radio programme debuts
American radio personalities People from Charlotte , North Carolina Living people Hidden categories : All articles with dead external links Articles with dead
external links from December 2017 Articles with permanently dead external links Wikipedia articles with MusicBrainz identifiers Talk Contents About Wikipedia
Add links This page was last edited on 26 April 2018 , at 04 : 50 . Text is available under the Creative Commons Attribution - ShareAlike License ; additional
terms may apply . By using this site , you agree to the Terms of Use and Privacy Policy . Wikipedia ® is a registered trademark of the Wikimedia Foundation ,
Inc. , a non-profit organization . About Wikipedia
</item 1>

<item 2>
Where the Red Fern Grows
Billy 's grandfather enters him into a championship coon hunt , putting him against experienced hunters and the finest dogs in the country . Before it starts ,
he enters Little Ann into a conformation contest , where she wins the silver cup . On the fourth night of the hunt , Old Dan and Little Ann tree three raccoons
, making it to the final round . The sixth night , they tree one before a blizzard hits . Billy , his father , grandfather , and the judge lose sight of the
dogs . When they finally find them , Billy 's grandfather sprains his ankle . They build a fire , and when Billy 's father chops down a tree , three raccoons
jump out . Old Dan and Little Ann take two of them down , and chase the third to another tree . In the morning , the hunters find them covered with ice circling
the tree . That raccoon wins them the championship , gold cup , and $300 of jackpot money . One night Old Dan and Little Ann tree a mountain lion , and it
attacks . Billy enters the fight with his axe , hoping to save his dogs , but they end up having to save him .
</item 2>

<item 3>
Graph query row:
last_name: Colman
</item 3>

<item 4>
The Last Man on Earth (TV series)
After the group says goodbye to Phil , Tandy learns that , despite Phil 's earlier claim that he had no middle name , his middle name was Stacy . Mark Boone
Junior as Patrick `` Pat '' Brown ( seasons 2 -- 4 ) , the first person Mike encounters after returning to Earth . A former tennis champion and ice cream truck
driver , he wanders the sea on a yacht , fearing that the virus has still contaminated the land and that anyone he meets could be carrying it . He also believes
the U.S. government has gone into hiding in bunkers and plotted a conspiracy to trap survivors . He abandons Mike in Miami when he thinks he has accidentally
killed him by exposing him to the virus . Between the events of `` Pitch Black '' and `` 30 Years of Science Down the Tubes '' , Pat meets two other survivors
named Darrell and Lewis while sailing around North America via the Northwest Passage . Armed with rifles , the three men approach the Malibu mansion at the
start of the third season .
</item 4>

<item 5>
Where the Red Fern Grows
Eventually , they kill the mountain lion , but Old Dan is badly wounded , and Billy finds his intestines in a bush . He dies late that night . Billy is
heartbroken , and Little Ann loses the will to live , stops eating , and dies of grief a few days later on Old Dan 's grave . Billy 's father tries to tell him
that it is all for the best , because with the money they received from winning the championship hunt , they can move to town . He goes to visit Old Dan and
Little Ann 's graves and finds a giant red fern between them . According to Native American legend , only an angel can plant one . He feels ready to move on
knowing that his dogs are always going to be remembered . Films ( edit ) The novel was made into a 1974 film starring Stewart Petersen , James Whitmore ,
Beverly Garland , and Jack Ging . It was followed by a sequel in 1992 , which starred Wilford Brimley , Chad McQueen , Lisa Whelchel , and Karen Carlson . The
film was remade in 2003 and starred Joseph Ashton , Dabney Coleman , Ned Beatty and Dave Matthews .
</item 5>

<item 6>
Where the Red Fern Grows
Upon the second submission to the Saturday Evening Post , it was accepted . It was first published in serialization in the Saturday Evening Post in 1961 under
the title The Hounds of Youth . Doubleday then accepted the book for publication . Rawls said Doubleday then `` broke my heart . '' They changed the title to
Where the Red Fern Grows , and attempted to market it to adult readers . For about six years , it languished on shelves and failed to sell . Doubleday was going
to put it out of print , but one agent named Mr. Breinholt from Salt Lake City fought for it and asked for just a few more months to market it . He got Rawls a
speaking engagement at the University of Utah to a conference of over 5,000 reading teachers and librarians . Copies of it were made available to them . When
they took it back to their schools , the children loved it , and orders began pouring in . Jim Trelease states , `` Each year since then , it has sold more
copies than the previous year . ''
</item 6>

<item 7>
Where the Red Fern Grows
SparkNotes : Where the Red Fern Grows . http://www.redfernfestival.com Retrieved from ``
https://en.wikipedia.org/w/index.php?title=Where_the_Red_Fern_Grows&oldid=818839735 '' Categories : 1961 American novels American children 's novels American
novels adapted into films Novels set in Oklahoma Children 's novels about animals Doubleday ( publisher ) books Ozarks in fiction 1961 children 's books Hidden
categories : Pages to import images to Wikidata Talk Contents About Wikipedia Čeština Кыргызча Simple English Edit links This page was last edited on 5 January
2018 , at 22 : 13 . Text is available under the Creative Commons Attribution - ShareAlike License ; additional terms may apply . By using this site , you agree
to the Terms of Use and Privacy Policy . Wikipedia ® is a registered trademark of the Wikimedia Foundation , Inc. , a non-profit organization . About Wikipedia
</item 7>

<item 8>
Where the Red Fern Grows
Every year in Tahlequah Oklahoma there is a Red Fern festival . It is listed below in the links . See also ( edit ) List of Where the Red Fern Grows Characters
Footnotes ( edit ) Jump up ^ Where the Red Fern Grows Discussion Guide Scholastic.com ^ Jump up to : Where the Red Fern Grows ( 1974 ) on IMDb Jump up ^ IMDb :
Where the Red Fern Grows : Part Two ^ Jump up to : Wilson Rawls , Dreams Can Come True , audio recording with commentary by Jim Trelease ^ Jump up to :
http://www.trelease-on-reading.com/rawls.html Jump up ^
https://news.google.com/newspapers?nid=336&dat=19740216&id=bMdSAAAAIBAJ&sjid=AH4DAAAAIBAJ&pg=5192,3528282&hl=en Jump up ^ `` All - Time Bestselling Children 's
Books '' . PublishersWeekly.com . Retrieved 2017 - 01 - 29 .
</item 8>

<item 9>
Where the Red Fern Grows
As he tries to call them off , they look at him sadly and he cuts the tree down , which takes him two days and costs him blistered hands . In the end , when he
's about to give up his effort , Billy offers a short prayer for strength to continue . A strong wind starts to blow and the tree falls . Old Dan and Little Ann
take the raccoon down . Billy , Old Dan , and Little Ann go hunting almost every night and become well - known in the Ozarks . Billy and his grandfather make a
bet with Rubin and Rainie Pritchard that Old Dan and Little Ann can tree the `` ghost coon '' . It leads them on a long , complicated hunt , and Rubin and
Rainie want to give up . When they finally have it treed , Billy refuses to kill it . Rubin then orders his dog , Old Blue , to attack Old Dan , who is smaller
; and Rubin starts to beat Billy . Little Ann helps Old Dan , and together they injure Old Blue ; Rubin runs to attack them with an axe , but he trips , falls
on it and kills himself .
</item 9>

<item 10>
Where the Red Fern Grows
Background ( edit ) In a talk given to a group of schoolteachers , Wilson Rawls related how he wrote the first version of the novel ( along with five full
novels , and hundreds of short stories and novelettes ) during the years that he worked on construction in Mexico and Idaho . He rolled the manuscripts up and
saved them in a trunk at his parents ' home . When he met his fiancée , Sophie , he did not want her to know about his failed dreams of becoming a writer , so
about a week before he got married he visited his parents and burned all his manuscripts . He then returned to Idaho and married Sophie . About three months
later , he confessed to his wife that he had burned all his manuscripts and had always dreamed of being a writer . She encouraged him to rewrite one of his
stories . He quit his job and wrote the novel in just three weeks . He said , `` I had it memorized . '' He would not let her read it until it was finished . He
said , `` I finished it on a Friday . I gave it to her Saturday morning and I went to town . I stayed in town all day .
</item 10>

<item 11>
Where the Red Fern Grows
I stayed in town all day . I knew she had time to read it . I called her on the phone . I just knew she was going to laugh at that writing ... but when I called
on the phone , she said , ' You get back out here to the house , I want to talk to you ... this is the most wonderful dog and boy story I 've ever heard in my
life . ' '' She encouraged him to lengthen the story , because she felt it was too short to be a novel but too long to be a short story . He went to work on
lengthening the manuscript . He wrote it longhand with no punctuation . She then typed it up and submitted it to the Saturday Evening Post . The Saturday
Evening Post rejected the manuscript in three weeks . Sophie then sent the manuscript to the Ladies ' Home Journal . She believed that a woman editor at the
Ladies ' Home Journal would like the story . About four months later , Rawls received a letter from the Ladies ' Home Journal saying that it was the wrong kind
of story for their magazine , but they wanted to send it to the Saturday Evening Post .
</item 11>

<item 12>
The Green Mile (novel)
He is later attacked by `` Wild Bill '' Wharton , consequently wets himself , and is teased by Delacroix for it . In retaliation , Percy deliberately sabotages
Delacroix 's execution . At the end of the story he is sent to the Briar Ridge mental institution , originally considered for a job but now as a patient , after
Coffey transferred Melinda 's disease to him which caused him to kill William Wharton . He eventually lives through a hospital fire and dies in 1965 . William
`` Wild Bill '' Wharton -- The antagonist of the story . He is on death row for various crimes . He does not like the nickname `` Wild Bill '' but prefers to be
called `` Billy the Kid '' , a name which he has tattooed on his forearm . When he first arrives he manages to convince the guards that he is in a drugged
stupor , only to attack and attempt to strangle to death Dean Stanton when they reach E Block . He continues to wreak havoc on the Mile and plays tricks such as
urinating on the guards , amongst other things . He is punished by being placed in solitary confinement , but never seems to learn his lesson .
</item 12>

<item 13>
Johnny Crawford
He played a young deputy Billy Norris , in The Big Valley episode `` The Other Face Of Justice '' in 1969 . While enlisted in the United States Army for two
years , Crawford worked on training films as a production coordinator , assistant director , script supervisor , and occasional actor . His rank was sergeant at
the time of his honorable discharge in December 1967 . In 1968 , Crawford played a soldier wanted for murder in `` By the Numbers '' , an episode of the popular
TV series Hawaii Five - O . The Resurrection of Broncho Billy was a USC student film Crawford agreed to do as a favor to his close friend , producer John
Longenecker . It won the 1970 Academy Award for Best Live Action Short Subject . The Naked Ape was a partially animated 1973 feature film starring Crawford and
Victoria Principal , produced by Hugh Hefner . In 1976 , Johnny Crawford co-starred as Ben Shelby in the tenth episode of season three of Little House on the
Prairie , `` The Hunters '' . In 1985 , Crawford appeared as Noah Paisley , sheriff 's deputy , in an episode of Murder , She Wrote .
</item 13>

<item 14>
Where the Red Fern Grows
On the way back home , he spends the night in Robber 's Cave in the Sparrow Hawk Mountains . There he builds a fire and plays with the puppies . While trying to
sleep , he hears a noise that he realizes is the cry of a mountain lion . In the morning , he continues on . He comes to a sycamore tree and sees the names Dan
and Ann carved inside a heart in the bark and decides to name the puppies Old Dan and Little Ann . To train Old Dan and Little Ann , Billy traps a raccoon with
the help of his grandfather and uses its pelt to teach them to hunt . During their training , their personalities become apparent : Old Dan is brave and strong
, while Little Ann is very intelligent . Both are very loyal to each other and to Billy . On the first night of hunting season , Billy takes Old Dan and Little
Ann out for their first hunt . He promises them that if they tree a raccoon , he will do the rest . They tree one in a large sycamore , which Billy had
previously nicknamed `` The Big Tree '' .
</item 14>

<item 15>
John Boy and Billy
John Boy and Billy - wikipedia John Boy and Billy Jump to : navigation , search : For other persons named Billy James , see Billy James ( disambiguation ) . For
the character `` John Boy '' , see The Waltons . The John Boy & Billy Big Show Genre Talk , Comedy , Politics , Sports Running time 4 hours per episode , Monday
through Friday Country of origin United States Language ( s ) English Home station WRFX 99.7 Syndicates Premiere Networks Starring John Isley , Billy James ,
Robert D. Raiford , Terry Hanson , Jeff Pillars Created by John Isley , Billy James Directed by Jeff Kent Produced by Jackie Curry - Lynch Recording studio
Charlotte , North Carolina Original release November 8 , 1986 -- present Website TheBigShow.com John Isley ( born August 15 , 1956 ) and Billy James ( born
August 31 , 1957 ) , known as John Boy & Billy are American radio hosts based in Charlotte , North Carolina . Their comedic morning program The John Boy & Billy
Big Show broadcasts from 6 : 00 a.m. to 10 : 00 a.m.
</item 15>

<item 16>
The Last Man on Earth (TV series)
His grave indicates that he was born in 1978 and died in 2023 . Jon Hamm as Darrell ( season 3 ) , a man who sails to Malibu with Pat and Lewis but is shot and
killed by Melissa in the ensuing confusion on their intentions . Laura Dern as Catherine ( season 3 ) , Pamela 's socialite friend , who purchases a bunker to
hide from the virus , but ultimately succumbs to it before she can enter . Timothy V. Murphy as Benjamin Brinton ( season 3 ) , Pamela 's husband , who dies
from the virus . Jack Black as Rear Admiral Roy Billups ( season 4 ) , a United States Navy officer and Pamela 's lover whom Pat shoots before she finally kills
Pat outright . Background and production ( edit ) The show originated from the writing team of Phil Lord and Christopher Miller , who had the idea initially for
a feature film . They approached longtime collaborator and former Saturday Night Live cast member Will Forte with the premise , who `` took a spark to it and
took it in his own direction '' , according to Miller . He was partially inspired by the series Life After People .
</item 16>

<item 17>
Where the Red Fern Grows
PublishersWeekly.com . Retrieved 2017 - 01 - 29 . Jump up ^
https://news.google.com/newspapers?nid=336&dat=19730929&id=3dBSAAAAIBAJ&sjid=G38DAAAAIBAJ&pg=6645,6875378&hl=en Jump up ^ `` The Catoosa County News - Google
News Archive Search '' . news.google.com . Retrieved 2017 - 01 - 29 . Jump up ^ `` Top 100 Children 's Novels # 34 : Where the Red Fern Grows by Wilson Rawls ''
. School Library Journal . Retrieved 2017 - 02 - 10 . Jump up ^ `` Wilson Rawls '' . Idaho Falls Public Library . Retrieved 2017 - 02 - 10 . External links (
edit ) Oracle Think Quest , Education Foundation : Where the Red Fern Grows . SparkNotes : Where the Red Fern Grows .
</item 17>

<item 18>
Where the Red Fern Grows
Once it has rested , Billy sets it free , knowing that it will return home . The experience reminds Billy of his childhood in the Ozark Mountains of Oklahoma .
He wants a dog , and his parents offer to get him a mongrel from a neighbor . He wants two coonhounds , but his parents tell him they can not afford them .
Billy finds a magazine ad for a Kentucky kennel which breeds Redbone Coonhounds and sells them for $25 each . He goes to work performing odd jobs and saves the
$50 he needs with the help of his grandfather . Since it takes two years to do so , his grandfather writes to see if the kennel will honor the ad . They do ,
and the price has dropped so the two puppies only cost $40 . Billy 's dogs are delivered to the freight depot in Tahlequah . His family does not have
transportation , so he finds his own way to get to the depot and walks through the hills . He picks up his puppies , which are a male and a female . He buys a
gift for each member of his family with his extra $10 before heading back home .
</item 18>

<item 19>
Where the Red Fern Grows
Reception ( edit ) Although sales of the novel began slowly , by 1974 over 90,000 copies had been sold . In 2001 , Publishers Weekly estimated that it had sold
6,754,308 copies . Today Where the Red Fern Grows is required reading in many American schools . One critic said it will please adults as well as children . I
remember crying so much through this book , and even today I tear up thinking of Old Dan and Little Ann . I also loaned this to my ( then ) children 's
librarian , because the library copy was always out . I even marked the pages , `` Get out tissue here . '' -- DeAnn Okamura I love , love , love this book with
all my heart and soul . My fourth grade teacher read it to me eons ago , and I 've read it to two of my three boys . There 's something about weeping together
uncontrollably that builds a community of readers ... -- Tess Alfonsin There is a statue of Billy and his dogs at the Idaho Falls Public Library . Every year in
Tahlequah Oklahoma there is a Red Fern festival .
</item 19>

<item 20>
Where the Red Fern Grows
Where the Red Fern Grows - wikipedia Where the Red Fern Grows Jump to : navigation , search For the film adaptations , see Where the Red Fern Grows ( 1974 film
) and Where the Red Fern Grows ( 2003 film ) . Where the Red Fern Grows First edition hardback cover Author Wilson Rawls Country United States Language English
Genre Children 's novel Publisher Doubleday Publication date 1961 Media type Print ( Hardcover ) Pages 245 pp ISBN 0 - 440 - 22814 - X OCLC 39850615 Where the
Red Fern Grows is a 1961 children 's novel by Wilson Rawls about a boy who buys and trains two Redbone Coonhound hunting dogs . Contents ( hide ) 1 Plot summary
2 Films 3 Background 4 Reception 5 See also 6 Footnotes 7 External links Plot summary ( edit ) When leaving work in Idaho 's Snake River Valley , Billy Colman
sees a pack of dogs attacking a stray coonhound . He takes the stray home to feed it . Once it has rested , Billy sets it free , knowing that it will return
home .
</item 20>
=== END ITEM id=7126ae65c3052e40 ===

=== ITEM id=38a3aa4dda42587c ===
Gold sentences and facts:
Sentence 0:  His television series credits include portraying Bret Maverick in "Maverick" (1957–1962) and "Bret Maverick" (1981–1982), Jim Rockford in "The Rockford Files" (1974–1980), and Jim Egan in "8 Simple Rules" (2003–2005).
  Fact 0.0: The subject of this sentence portrayed Bret Maverick in the series Maverick from 1957 to 1962.
  Fact 0.1: The subject of this sentence portrayed Bret Maverick in the series Bret Maverick from 1981 to 1982.
  Fact 0.2: The subject of this sentence portrayed Jim Rockford in the series The Rockford Files from 1974 to 1980.
  Fact 0.3: The subject of this sentence portrayed Jim Egan in the series 8 Simple Rules from 2003 to 2005.
Sentence 1: The Notebook is a 2004 American romantic drama film directed by Nick Cassavetes and based on the 1996 novel of the same name by Nicholas Sparks.
  Fact 1.0: The Notebook is a 2004 film.
  Fact 1.1: The Notebook is an American romantic drama film.
  Fact 1.2: The Notebook was directed by Nick Cassavetes.
  Fact 1.3: The Notebook is based on a 1996 novel.
  Fact 1.4: The 1996 novel has the same name as the film The Notebook.
  Fact 1.5: The 1996 novel was written by Nicholas Sparks.

Retrieved items:
<item 1>
James Garner filmography
The following is the filmography for American actor James Garner.

 Garner was known for prominent roles in films such as "Sayonara" (1957) with Marlon Brando, "Cash McCall" (1960) with Natalie Wood, "The Great Escape" (1963)
with Steve McQueen, "The Thrill of It All" (1963) with Doris Day, "Move Over, Darling" (1963) with Doris Day, "The Wheeler Dealers" (1963) with Lee Remick,
Paddy Chayevsky's "The Americanization of Emily" (1964) with Julie Andrews, "Hour of the Gun" (1967), "Marlowe" (1969) with Bruce Lee, "Support Your Local
Sheriff!

"
</item 1>

<item 2>
Mercury Rising
Mercury Rising is a 1998 American political action thriller film starring Bruce Willis and Alec Baldwin.

 Directed by Harold Becker, the movie is based on Ryne Douglas Pearson's 1996 novel originally published as "Simple Simon".

 Willis plays Art Jeffries, an undercover FBI agent who protects a 9-year-old boy with autism who is targeted by government assassins after he cracks a top
secret government code.
</item 2>

<item 3>
Sleepless in Seattle
Sleepless in Seattle is a 1993 American romantic comedy-drama film directed and co-written by Nora Ephron, based on a story by Jeff Arch.

 It stars Tom Hanks and Meg Ryan, alongside a supporting cast featuring Bill Pullman, Ross Malinger, Rob Reiner, Rosie O'Donnell, Gaby Hoffmann, Victor Garber,
and Rita Wilson.

 The film was a critical and commercial success, grossing over $220 million worldwide.
</item 3>

<item 4>
Moonstruck
Moonstruck is a 1987 American romantic comedy film directed by Norman Jewison and written by John Patrick Shanley.

 It is about a widowed 37-year-old Italian-American woman (Cher) who falls in love with her fiancé's (Danny Aiello) estranged, hot-tempered younger brother
(Nicolas Cage).

 Vincent Gardenia and Olympia Dukakis play supporting roles.
</item 4>

<item 5>
James Garner filmography
(1969) with Walter Brennan, "Murphy's Romance" (1985) with Sally Field, "Sunset" (1988) with Bruce Willis, "Maverick" (1994) with Mel Gibson and Jodie Foster,
"Divine Secrets of the Ya-Ya Sisterhood" (2002), and "The Notebook" (2004) with Ryan Gosling and Rachel McAdams.

 His television series credits include portraying Bret Maverick in "Maverick" (1957–1962) and "Bret Maverick" (1981–1982), Jim Rockford in "The Rockford Files"
(1974–1980), and Jim Egan in "8 Simple Rules" (2003–2005).
</item 5>

<item 6>
License to Wed
License to Wed is a 2007 American romantic comedy film starring Robin Williams, Mandy Moore and John Krasinski, and directed by Ken Kwapis.

 The film was released in theaters on July 3, 2007.
</item 6>

<item 7>
Jack &amp; Diane (film)
Jack & Diane is a 2012 American romantic horror film written and directed by Bradley Rust Gray, and starring Riley Keough and Juno Temple.

 Olivia Thirlby and Ellen Page were originally cast for the lead roles in 2008 before the project was postponed.
</item 7>

<item 8>
The Country Girl (1954 film)
The Country Girl is a 1954 American drama film directed by George Seaton and starring Bing Crosby, Grace Kelly, and William Holden.

 Adapted by George Seaton from Clifford Odets' 1950 play of the same name, the film is about an alcoholic has-been actor struggling with the one last chance
he's been given to resurrect his career.

 Seaton won the Academy Award for Best Writing, Adapted Screenplay.

 It was entered in the 1955 Cannes Film Festival.
</item 8>

<item 9>
Enamorada (film)
Enamorada ("Enamoured") is a 1946 Mexican drama film directed by Emilio Fernández and starring María Félix and Pedro Armendáriz.

 The film was remade in 1950 as "The Torch" with Armendáriz repeating his role alongside Paulette Goddard who was credited as an associate producer on the film.
</item 9>

<item 10>
Juliet Weber works in the film industry as a producer, director, writer, and editor. She co-produced *Fastpitch* (2000) and *Unchained Memories* (2003).
</item 10>

<item 11>
List of American films of 2004
A list of American films released in 2004. "

Million Dollar Baby" won the 2004 Academy Award for Best Picture and "Crash" won the 2005 Academy Award for Best Picture. "

The Aviator" won the BAFTA Award for Best Film and the Golden Globe Award for Best Motion Picture – Drama. "

Sideways" won the Golden Globe Award for Best Motion Picture – Musical or Comedy and the Satellite Award for Best Film – Musical or Comedy. "

Hotel Rwanda" won the Satellite Award for Best Film – Drama.
</item 11>

<item 12>
In Country
In Country is a 1989 American drama film produced and directed by Norman Jewison, starring Bruce Willis and Emily Lloyd.

 The screenplay by Frank Pierson and Cynthia Cidre was based on the novel by Bobbie Ann Mason.

 The original music score was composed by James Horner.

 Willis earned a best supporting actor Golden Globe nomination for his role.
</item 12>

<item 13>
Bride and Prejudice
Bride and Prejudice is a 2004 romantic drama film directed by Gurinder Chadha.

 The screenplay by Chadha and Paul Mayeda Berges is a Bollywood-style adaptation of "Pride and Prejudice" by Jane Austen.

 It was filmed primarily in English, with some Hindi and Punjabi dialogue.

 The film released in the United States on 11 February 2005 and was well received by critics.
</item 13>

<item 14>
The Notebook
The Notebook is a 2004 American romantic drama film directed by Nick Cassavetes and based on the 1996 novel of the same name by Nicholas Sparks.

 The film stars Ryan Gosling and Rachel McAdams as a young couple who fall in love in the 1940s.

 Their story is narrated from the present day by an elderly man (portrayed by James Garner) telling the tale to a fellow nursing home resident (played by Gena
Rowlands, who is Cassavetes's mother).
</item 14>

<item 15>
The collection spans films and TV from 1947–2010: Bruce Willis’s dramas, action comedies and thrillers include *In Country* (Golden Globe-nominated), *Last Man
Standing* (a *Yojimbo* remake), *The Whole Nine Yards* and *Cop Out*. Other highlights: *The Bears and I*; teen comedies *Can’t Buy Me Love* and *The Night
Before*; *The Country Girl* (Oscar-winning screenplay
</item 15>

<item 16>
Mister Buddwing
Mister Buddwing is a 1966 American film drama directed by Delbert Mann and starring James Garner.
</item 16>

<item 17>
Cash McCall
Cash McCall is a 1960 American romantic drama film in Technicolor from Warner Bros., produced by Henry Blanke, directed by Joseph Pevney, that stars James
Garner and Natalie Wood.

 It is based upon the novel of the same name by Cameron Hawley about a man who buys moribund businesses in order to refurbish them and then sell them on at
considerable profit.

 The film's screenplay is by Lenore J. Coffee and Marion Hargrove.
</item 17>

<item 18>
Sexual Life
Sexual Life is a 2005 comedy-drama, independent film written and directed by Ken Kwapis, who would go on to chronicle modern romantic life in the better-known
"He's Just Not That Into You" in 2009.

 Produced by Ken Aguado and distributed by Showtime Independent Films.

 Cast members include Azura Skye, Carla Gallo, Anne Heche, Elizabeth Banks, Tom Everett Scott, and Steven Weber.
</item 18>

<item 19>
Milan (2004 film)
Milan is a 2004 romantic drama film released under Star Cinema, ABS-CBN Film Productions, Inc. in the Philippines.

 It stars Claudine Barretto and Piolo Pascual.

 It is a love story written by Raymond Lee, and under Olivia Lamasan's direction.

 The movie made more than P100 million in the box office.
</item 19>

<item 20>
The New Maverick
The New Maverick is a 1978 made-for-TV movie based on the 1957 television series "Maverick", with James Garner as Bret Maverick, Charles Frank as newcomer
cousin Ben Maverick (son of Beau Maverick), Jack Kelly as Bart Maverick, and Susan Sullivan as Poker Alice Ivers.

 Garner had been 29 years old at the beginning of the original series and was 50 while filming "The New Maverick".

 The TV-movie was a pilot for the series "Young Maverick", which featured Frank and only lasted a few episodes.

 Directed by Hy Averback and written by Juanita Bartlett, the movie was filmed while Garner's series "The Rockford Files" was on hiatus.

 Garner would later star in "Bret Maverick", another attempt at a television series revival inspired by this TV-movie, for the 1981-82 season.
</item 20>
=== END ITEM id=38a3aa4dda42587c ===
