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

=== ITEM id=578ae4cc50e1d2ca ===
Gold sentences and facts:
Sentence 0: `` Knightfall '' is a 1993 - 1994 Batman story arc published by DC Comics . It consists of a trilogy of storylines that ran from 1993 to 1994 , consisting of `` Knightfall '' , `` Knightquest '' , and `` KnightsEnd '' . The story takes place over approximately six months . Bruce Wayne ( Batman ) suffers burnout and is systematically assaulted and crippled by a `` super steroid '' - enhanced genius named Bane . Wayne is replaced as Batman by an apprentice named Jean - Paul Valley ( a.k.a. Azrael ) , who becomes increasingly violent and unstable , tarnishing Batman 's reputation . Eventually , Wayne is healed through paranormal means , and reclaims his role as Batman .
  Fact 0.0: 'Knightfall' is a 1993-1994 Batman story arc published by DC Comics.
  Fact 0.1: Knightfall consists of a trilogy of storylines that ran from 1993 to 1994.
  Fact 0.2: The trilogy consists of 'Knightfall', 'Knightquest', and 'KnightsEnd'.
  Fact 0.3: The story takes place over approximately six months.
  Fact 0.4: Bruce Wayne (Batman) suffers burnout.
  Fact 0.5: Bruce Wayne (Batman) is systematically assaulted and crippled by a 'super steroid'-enhanced genius named Bane.
  Fact 0.6: Wayne is replaced as Batman by an apprentice named Jean-Paul Valley (a.k.a. Azrael).
  Fact 0.7: Jean-Paul Valley becomes increasingly violent and unstable.
  Fact 0.8: Jean-Paul Valley tarnishes Batman's reputation.
  Fact 0.9: Eventually, Wayne is healed through paranormal means.
  Fact 0.10: Eventually, Wayne reclaims his role as Batman.

Retrieved items:
<item 1>
Batman: Knightfall
After this encounter , Bane 's men assault Batman before he himself makes his move and attacks him at Wayne Manor , his home as his alter - ego -- by this time
; Bane had deduced the secret identity of Batman . The fight between Bruce Wayne and Bane is detailed in Batman # 497 . By this time , Batman is so exhausted
from the exertion of catching the escaped criminals that he can not even defend himself ; Bane beats him mercilessly before breaking Wayne 's back over his knee
inside the Batcave below the manor , symbolically `` breaking '' Batman . Bane takes the grievously - wounded Wayne ( still costumed in the Batman outfit )
downtown to Gotham Square and throws him from a rooftop to demonstrate his superiority to the populace . Quick action by Robin and Alfred spares Batman 's life
, but at great cost - he is left a paraplegic . With Batman incapacitated , Bane assumes control of Gotham City 's underworld and takes over several illegal
operations within it . After his defeat , Bruce Wayne enlists the aid of Dr.
</item 1>

<item 2>
Batman: Knightfall
In the climax to Year One of Injustice : Gods Among Us , Superman confronts Batman in the Batcave as Batman is downloading the formula to a pill that can grant
the user superhuman strength and durability , stolen from the Fortress of Solitude . While Superman does not want to kill Batman , he chooses to paralyze him by
breaking his back in a similar fashion to Bane ( albeit by standing on Batman 's back instead of slamming him over his knee as Bane did ) . This puts Batman out
of commission for much of Year Two as he heals . Reception ( edit ) IGN Comics # 15 ranked Batman : Knightfall Part One - Broken Bat on a list of the 25
greatest Batman graphic novels , saying : `` What makes ' Knightfall , Part One ' so memorable is not the actually snapping of Batman 's back . It 's the quick
fall into despair that proves most shocking . The ending is a foregone conclusion as Batman is worn down both physically and mentally . The Batman 's spirit is
broken before his vertebrae and that 's a feat you 'll never see accomplished anywhere else . ''
</item 2>

<item 3>
Batman: Knightfall
Finally , in the midst of an attack by the final martial artist , Bruce feigns using the `` Leopard Blow '' fatal maneuver Shiva had taught him , leaving his
would - be assailant apparently dead . Shiva finally declares him worthy of fighting her at some point in the future , with Bruce only revealing his adversary
's survival after her departure . Now back in fighting shape , Bruce returns to the Batcave and resumes his role as Batman . Along with Robin and Nightwing , he
tracks Valley down to Selkirk 's penthouse . Coincidentally , Catwoman is chasing the same man because he owns a neural enabler which might allow her paraplegic
friend to walk again . Selkirk already wants to kill Jean - Paul for destroying a valuable weapons cache in Gotham Harbor . When they eventually all meet , mass
fighting and gunfire ensue . The battle ends with Selkirk 's helicopter crashing into the Gotham Narrows Bridge while Bruce and Jean - Paul fight on the
attached Batrope ; Jean - Paul falls aflame into the Gotham River .
</item 3>

<item 4>
Batman: Knightfall
`` Prodigal '' was utilized as a way of tying up the numerous loose ends that `` Knightfall '' left , with Killer Croc , the Ventriloquist , the Ratcatcher and
Two - Face , along with many other , less notorious escaped inmates being returned to prison . In doing so , Dick avenges his worst mistake from his days as
Robin , when a mistake in a confrontation with Two - Face caused a man to die and nearly killed Bruce . He also comes to appreciate the incredible physical and
mental burden Bruce places on himself in donning the Batsuit . During the story , a firm bond arises between Dick and Tim as they share Wayne Manor together in
Bruce 's and Alfred 's absence . It is revealed later in `` No Man 's Land '' that Bruce also used this time to set up contingency bases throughout Gotham . ``
Troika '' ( edit ) Batman 's costume 's debut during `` Troika . ''
</item 4>

<item 5>
Batman: Knightfall
Valley becomes compelled by a desire to be a better Batman than Bruce Wayne , especially when he discovers his lack of interest in detective work caused him to
make false assumptions about Catwoman ( he thought she would sell a powerful nerve gas to terrorists when she merely wanted to dispose of it so it could not be
used to hurt anyone ) . His questionable behavior climaxes when he encounters the serial killer Abattoir , who is keeping an innocent prisoner in a secret
torture chamber : Jean - Paul purposely lets Abattoir die , thereby condemning the prisoner to death as well . Other villains Jean - Paul faces include Mr.
Freeze , the Trigger Twins , Gunbunny & Gunhawk , the Tally Man and Clayface III and IV ; the most notable encounters are with Catwoman and the Joker , both of
whom could tell Valley was not the original Batman . `` Knightquest : The Search '' follows Bruce Wayne and Alfred Pennyworth 's search for Jack Drake and
Shondra Kinsolving , the father of the current Robin and the physical therapist with whom Bruce Wayne had fallen in love during his rehabilitation sessions
respectively . Their investigation leads them to the Caribbean and then Great Britain .
</item 5>

<item 6>
Batman: Knightfall
`` Whatever Happened to the Caped Crusader ? '' `` Batwoman : Elegy '' `` Bruce Wayne : The Road Home '' `` Night of the Owls '' `` Death of the Family '' ``
Zero Year '' `` Endgame '' `` Robin War '' Inter-company crossovers Batman / Aliens Batman / Hellboy / Starman Batman / Daredevil : King of New York Batman /
Judge Dredd : Judgment on Gotham Batman & Spider - Man : New Age Dawning Batman / Tarzan : Claws of the Cat - woman Batman / Teenage Mutant Ninja Turtles Batman
/ The Spirit Batman versus Predator Daredevil / Batman : Eye for an Eye Spawn / Batman Batman - Spawn : War Devil Superman and Batman versus Aliens and Predator
Spider - Man and Batman : Disordered Minds Incomplete All Star Batman & Robin , the Boy Wonder Batman : The Dark Prince Charming Batman : White Knight Related
topics Batman : Anarky Batman : Child of Dreams Batman : Haunted Knight The Batman Chronicles Batman Legends Elseworlds Publications are listed alphabetically
by published titles . Storylines are listed in publication order . Compiled without respect for canon or `` current '' continuity .
</item 6>

<item 7>
Batman: Knightfall
After his defeat , Bruce Wayne enlists the aid of Dr. Shondra Kinsolving to rehabilitate him and asks Jean - Paul Valley to take up the mantle of Batman so that
Gotham has a protector . Tim Drake argues with Bruce to allow Dick Grayson ( the former Robin and then - current Nightwing ) to become Batman , as he is more
experienced and mentally competent . Bruce replies that Grayson has his own responsibilities and would only take up the mantle of the Bat reluctantly ( Dick
later expressed resentment at not being asked to stand in as Batman ) . Bruce 's rationale for this decision is revealed in later issues - secretly , he does
not want Dick to have to face Bane , as he knows Dick 's character will compel him to try . Indeed , Bruce gives Jean - Paul strict orders never to engage Bane
in combat -- and when Jean - Paul does face Bane , only his modified gloves save Jean - Paul from being thrown to his death .
</item 7>

<item 8>
Batman: Knightfall
When Bruce finally returns for good , he wears a sturdier , all - black Batsuit made of Kevlar ( inspired by the costume of the Tim Burton Batman films ) , and
drives a new , state - of - the - art Batmobile . He fights former Soviet agents Colonel Vega ( who teamed with Asp in `` Knightquest : The Search '' ) ,
KGBeast , and Dark Rider , in order to foil a plot to nuke Gotham City with a device the size and shape of a baseball . ( Troika is the Russian word for `` trio
'' . ) The saga also shows how Batman makes changes to his life as Bruce Wayne , his relationships with his `` family '' , plans to live without Alfred , and
copes with the decision of making Jean - Paul his replacement . Nightwing : Alfred 's return ( edit ) A one - shot that features the return of Alfred after his
resignation during `` KnightQuest : The Search '' . It has Nightwing going to England in order to track Alfred down . Azrael ( edit ) Main article : Azrael (
comic book ) A new series following Jean - Paul Valley was begun in April 1995 , titled Azrael .
</item 8>

<item 9>
Batman: Knightfall
Art by Mike Gustovich . Bruce reaffirms his partnership with Tim , resolving the tension caused by Bruce 's unwillingness to accept help during the Arkham
prison break . Bruce passes the mantle of Batman to Grayson so he can re-evaluate what it will take to restore his aura of invincibility . This begins the
Prodigal storyline , a reference to Dick Grayson essentially being Bruce 's prodigal son ; Bruce had adopted Dick after his parents were murdered . Because of
the events of the entire arc , considerable time passes before Commissioner Gordon restores his trust in the idea of a Batman working for good . Gordon can tell
that he is not looking at the original Batman ( based on Jean - Paul 's costume and Dick 's height , and the fact that Jean - Paul was more than ready to kill
people ) , and he refuses to place blind trust in a costume after spending so long learning to trust the man .
</item 9>

<item 10>
Batman: Knightfall
Its performers are : Bob Sessions as Batman Michael Gough as Alfred Pennyworth Daniel Marinker as Robin Peter Marinker as Bane , Jack Drake Kerry Shale as Jean
Paul Valley , The Joker , The Cavalier , Thomas Wayne William Roberts as Commissioner James Gordon , Amygdala , Carlton LeHa , Tough Tony Lorelei King as Renee
Montoya , Leslie Thompkins , Lady Shiva , Young Bruce , Martha Wayne , Sarah Essen Eric Meyers as Harvey Bullock , Colonel Vega , Batcave Computer , Joe Chill ,
Bird , Jeremiah Arkham , Firefly , Nomoz Michael Roberts as The Ventriloquist , Film Freak , Simpson Flanders , Benedict Asp , Hood Alibe Parsons as Shondra
Kinsolving James Goode as Nightwing , The Scarecrow Stuart Milligan as Riddler , Maxie Zeus Chris Emmett as Mad Hatter Vincent Marzello as Armand Krol ,
Abattoir , Mr. Zsasz Action figures ( edit ) In 1994 , Kenner released the Legends of Batman action figure collection .
</item 10>

<item 11>
Batman: Knightfall
It also includes a selection of challenge maps featuring characters and enemies from the storyline . Bane makes reference to `` breaking the bat '' on a few
occasions and in multiplayer , Bane can perform the backbreaker to instantly kill Batman or Robin . In Batman : Arkham Knight , Azrael appears in a sidequest in
which he expresses his interest in becoming Batman 's successor ( though this is the Michael Lane version ) , referencing Azrael replacing Batman in the
Knightfall storyline . In the game 's ending , Batman activates the Knightfall protocol after Scarecrow reveals to the world he 's Bruce Wayne . He is
supposedly killed when he arrives home and Wayne Manor explodes ( though a likely scenario is that he faked his death ) and a new Batman emerged protecting
Gotham 's streets afterwards . Whether this is Bruce or a successor is never shown .
</item 11>

<item 12>
Batman: Knightfall
During this fight , if the player is caught by Bane he executes the infamous back breaker . The famous back - breaking scene was referenced in Batman : Arkham
Asylum , where if the player loses the fight with Bane , one of the death scenes shows Bane breaking Batman over his knee . Another reference is where Batman
threatens , `` No , Bane . This time , I break you ! '' before knocking Bane down with the Batmobile . In Lego Batman : The Videogame for the Xbox 360 , the
achievement Atomic Backbreaker is acquired by using Bane to give Batman the famous back - breaker . An alternate skin for Bane inspired by `` Knightfall '' can
be unlocked in Injustice : Gods Among Us by rating the mobile app version . Also , Bane 's super move is known as `` Break the Bat '' , which involves striking
his opponent 's back over his knee . In the video game , Batman : Arkham Origins , exclusive DLC for the PlayStation 3 includes a Batman skin based on the ``
Knightfall '' storyline . It also includes a selection of challenge maps featuring characters and enemies from the storyline .
</item 12>

<item 13>
Batman: Knightfall
Bruce then opens a hatch to the outside , which covered the very hole he fell into as a child , allowing sunlight to enter the night lenses in Jean - Paul 's
helmet . After being momentarily blinded , Jean - Paul removes his cowl , sees Bruce standing over him in the original Batman costume and concedes defeat ,
saying `` You are the Batman ... You 've always been the Batman ... and I am nothing ... '' Bruce comforts Jean - Paul , who leaves to wander the streets of
Gotham , homeless and destitute . Bruce decides not to take Jean - Paul to the police because it was his decision to make Jean - Paul the Batman , leading to
his subsequent breakdown . `` KnightsEnd '' was collected into a trade paperback about a year later . Originally released as Batman : KnightsEnd , recent
editions retitled it as Knightfall Volume 3 . Aftermath ( edit ) `` Prodigal '' ( edit ) Dick Grayson assuming the role of Batman during the `` Prodigal ''
storyline from Batman # 513 ( Dec. 1994 ) , a homage to Dick 's first appearance as Robin in Detective Comics # 38 ( 1940 ) . Art by Mike Gustovich .
</item 13>

<item 14>
Batman: Knightfall
The two characters were quickly added to the cast in the monthly Batman titles , with Azrael being a superhero - in - training who fights alongside Batman ,
while Bane was introduced as a supervillain . Within the regular series , the buildup to `` Knightfall '' begins with a six - issue run in Batman # 484 - 489 (
September 1992 - February 1993 ) , in which Batman ( at the onset of a personal psychological mid-life crisis ) is forced to deal , in rapid succession , with
the returning villain Black Mask and his gang ( who target Bruce Wayne and Lucius Fox ) , a crazed killer called Metalhead , and a sharpshooter assassin hired
by an imprisoned mobster to murder Commissioner Gordon . Batman begins to feel he has lost his edge , especially after his failure to capture Black Mask . He
finds himself unable to meditate or even focus . As Bruce Wayne , he contacts holistic therapist Shondra Kinsolving for treatment . He also assigns Robin ( Tim
Drake ) to train Jean - Paul Valley in detective work to aid them as an ally , hoping to guide Valley 's brainwashing away from making him a villainous threat .
</item 14>

<item 15>
Batman: Knightfall
Despite the advice of everyone in his life , including Dr. Kinsolving , Bruce refuses to rest , and continues to pursue his self - imposed duty despite his
worsening condition ( although not explicitly noted as a cause , these events take place immediately after the death of Superman , Batman 's peer , elsewhere in
the DC Universe ) . The next storyline , in Detective Comics # 654 - 656 ( December 1992 - February 1993 ) , involves a young military student usurping power in
Gotham 's underworld and assaulting a police station , with Bruce 's fatigue continuing to worsen . At the conclusion of this story , Bane and his henchman are
shown monitoring Batman 's performance . Bane begins a series of encounters letting Batman know of his presence and his intentions . In the following issues ,
Bane interferes with encounters pitting villains Killer Croc and Riddler against Batman , and , to test Batman 's limits , goes so far as to inject Riddler with
the Venom drug .
</item 15>

<item 16>
Batman: Knightfall
Zsasz , Cornelius Stirk , Abattoir , and Amygdala . The scenario creates a rift in the relationship between Robin and Batman , as Batman irrationally seeks to
face the outbreak alone -- in later issues , Robin asks Batman if he is even needed as his sidekick anymore . A later flashback to this time period ( Showcase '
93 # 7 - 8 ) shows Batman pursuing Two - Face alone , being trapped and kidnapped to stand a mock trial ; he is saved only by a rescue attempt from Robin . Bane
breaks Batman 's back in a splash page from Batman # 497 ( July 1993 ) . Art by Jim Aparo . Over the next few issues , Batman becomes weaker and weaker as each
criminal is put away . The rescue of Mayor Krol from the teaming of the Joker and Scarecrow pushes Batman to his mental and physical limits : a dose of
Scarecrow 's fear gas makes him relive the murder of Jason Todd , which he considers to be his greatest failure .
</item 16>

<item 17>
Batman: Knightfall
Continuity ( edit ) The bulk of the events in the Knightfall saga are estimated to take place in the tenth or eleventh year of Batman 's career by most
reckonings , including official DC timelines . It begins within a few months of Tim Drake assuming the role of the third Robin . Dick Grayson 's wedding to
Starfire occurs very shortly after Bruce Wayne 's injury . It is an election year , and Armand Krol is campaigning for re-election as mayor both before and
after the story arc . The initial scenes of the prelude mini-series Batman : Sword of Azrael # 1 - 4 take place during the Gotham City `` Founders Day '' parade
. A meeting between Selina Kyle and Bruce Wayne on his airplane is explicitly described as the first Post-Crisis out - of - costume interaction between the two
. As the contemporary Batmobile was destroyed in `` KnightsEnd '' , the original Batmobile ( with the large hood ornament ) was used by Batman and Robin for
several issues following .
</item 17>

<item 18>
Batman: Knightfall
During the breakout at Arkham Asylum , Batman and Robin both wear a black arm band with the S - shield engraved on it . The two stories involved DC Comics 's
most prominent characters . Similar stories followed for Green Lantern , Wonder Woman , Aquaman , and Green Arrow , with Green Lantern Hal Jordan being driven
insane and replaced with Kyle Rayner , a new Wonder Woman being appointed by Hippolyta , Aquaman losing his hand , and Green Arrow dying in a plane crash as his
long - lost son took over the role . In the opening of the novelisation , KnightFall , Dennis O'Neil stated that part of the reason `` Knightfall '' was written
was due to the recent popularity of more `` ruthless '' heroes such as the Terminator and James Bond in films , as editors were starting to wonder if readers
would prefer a Batman who was willing to kill his opponents . During DC vs. Marvel , Bane attempts to break Captain America 's back in a fight in a similar
maneuver , but is caught off - guard when Captain America 's shield returns to its owner to strike Bane in the back of the head and knock him out .
</item 18>

<item 19>
Batman: Knightfall
Television ( edit ) The Flash alluded to Knightfall in the episode `` Enter Zoom . '' The Flash 's enemy Zoom overpowers Barry in their battle and breaks his
back . He then goes to Central City News and the police department holding Barry 's broken body while taunting Central City of his victory similar to what Bane
did to Batman . After Zoom escapes , Barry 's accelerated healing allows him to heal from his damaged back , although he takes some time to recover from the
psychological effects of the beating . Animation ( edit ) The character Bane was quickly added to the roster of villains in Batman : The Animated Series . He
appeared in the episode `` Bane '' as an assassin rather than the mastermind as he was in the comics . He was hired by the mobster Rupert Thorne to eliminate
Batman , and in turn by Thorne 's moll to eliminate Thorne afterwards . Bane eventually fought Batman on board a boat ( where Robin had been kidnapped and tied
up ) , but before he could break his back as he did in the comics , Batman thrusts a crumpled batarang into the controls that inject Bane with Venom .
</item 19>

<item 20>
Batman: Knightfall
Returning to Gotham , Bruce meets with Tim . Even though Jean - Paul disobeyed Bruce 's order to refrain from attacking Bane , Bruce is sufficiently impressed
with Jean - Paul 's results . Bruce decides to retire and allow Jean - Paul to continue as Batman . But when Robin tells Bruce of the circumstances surrounding
Abattoir 's death , Bruce sneaks into the Batcave and demands that Jean - Paul step down . Jean - Paul refuses and tells Bruce to leave the cave and never come
back . To rehabilitate his skills due to his lost reflexes after so long out of action , Bruce asks the famed assassin Lady Shiva to retrain him ( using a mask
to conceal his identity and arguing that she will do it for the same reason that she does anything ; it might be interesting ) . Instead , Shiva pits Bruce
against several vengeful expert martial artists , having killed their master while wearing a distinctive tengu mask that carries a motif of a bat that she
subsequently gives to Batman . Shiva 's caveat is that these attacks will continue indefinitely until Bruce Wayne breaks his vow to never kill .
</item 20>
=== END ITEM id=578ae4cc50e1d2ca ===

=== ITEM id=5ece55cc1e46a9ee ===
Gold sentences and facts:
Sentence 0: Underdog is a 2007 American family superhero comedy film based on the 1960s cartoon series of the same name.
  Fact 0.0: Underdog is a 2007 American film.
  Fact 0.1: Underdog is a family superhero comedy film.
  Fact 0.2: Underdog is based on the 1960s cartoon series of the same name.
Sentence 1: Bambi is a 1942 American animated film directed by David Hand (supervising a team of sequence directors), produced by Walt Disney and based on the book "Bambi, a Life in the Woods" by Austrian author Felix Salten.
  Fact 1.0: Bambi is a 1942 American animated film.
  Fact 1.1: Bambi was directed by David Hand.
  Fact 1.2: David Hand supervised a team of sequence directors on Bambi.
  Fact 1.3: Bambi was produced by Walt Disney.
  Fact 1.4: Bambi is based on the book 'Bambi, a Life in the Woods'.
  Fact 1.5: The book 'Bambi, a Life in the Woods' was written by Austrian author Felix Salten.

Retrieved items:
<item 1>
List of Walt Disney Pictures films
This is a list of films released theatrically under the Walt Disney Pictures banner (known as that since 1983, with "Never Cry Wolf" as its first release) and
films released before that under the former name of the parent company, Walt Disney Productions (1929–1983).

 Most films listed here were distributed in the United States by the company's distribution division, Walt Disney Studios Motion Pictures (formerly known as
Buena Vista Distribution Company [1953–1987] and Buena Vista Pictures Distribution [1987–2007]).

 The Disney features produced before "Peter Pan" (1953) were originally distributed by RKO Radio Pictures, and are now distributed by Walt Disney Studios Motion
Pictures.
</item 1>

<item 2>
Bosko
Bosko is an animated cartoon character created by animators Hugh Harman and Rudolf Ising.

 Bosko was the first recurring character in Leon Schlesinger's cartoon series, and was the star of 39 "Looney Tunes" shorts released by Warner Bros. He was
voiced by Carman Maxwell, Johnny Murray, and Ruby Dandridge during the 1920s and 1930s, and once by Don Messick during the 1990s.
</item 2>

<item 3>
Get a Horse!
Get a Horse!

 is a 2013 American 3D animated slapstick comedy short film, produced by Walt Disney Animation Studios.

 Combining black-and-white hand-drawn animation and color CGI animation, the short features the characters of the late 1920s "Mickey Mouse" cartoons, and
features archival recordings of Walt Disney in his posthumous role as Mickey Mouse.

 It is the first original Mickey Mouse theatrical animated short since "Runaway Brain" (1995), and the first appearance of Oswald the Lucky Rabbit in a Disney
animated production in 85 years.
</item 3>

<item 4>
The Rescuers
The Rescuers is a 1977 American animated comedy-drama adventure film produced by Walt Disney Productions and first released on June 22, 1977, by Buena Vista
Distribution.

 The 23rd Disney animated feature film, the film is about the Rescue Aid Society, an international mouse organization headquartered in New York City and
shadowing the United Nations, dedicated to helping abduction victims around the world at large.

 Two of these mice, jittery janitor Bernard (Bob Newhart) and his co-agent, the elegant Miss Bianca (Eva Gabor), set out to rescue Penny (Michelle Stacy), an
orphan girl being held prisoner in the Devil's Bayou by treasure huntress Madame Medusa (Geraldine Page).
</item 4>

<item 5>
Bosko the Musketeer
Bosko the Musketeer is an American animated short film.

 It is a "Looney Tunes" cartoon, featuring Bosko, the first star of the series.

 It was released on August 12, 1933, although some sources note September 16 as a date; this is problematic, as that would imply that the last films featuring
Bosko as the star of Warner Bros. cartoons were released after the first film featuring Buddy, the second star of the series.

 It was, like most "Looney Tunes" of the time, directed by Hugh Harman; Frank Marsales was the musical director.
</item 5>

<item 6>
Pete (Disney)
Pete (also called Peg-Leg Pete, Pistol Pete and Black Pete, among other names) is an anthropomorphic cartoon character created in 1925 by Walt Disney and Ub
Iwerks.

 He is a character of The Walt Disney Company and often appears as a nemesis and the main antagonist in Mickey Mouse universe stories.

 He was originally an anthropomorphic bear but with the advent of Mickey Mouse in 1928, he was defined as a cat.

 Pete is the oldest continuing Disney character, having debuted three years before Mickey Mouse in the cartoon "Alice Solves the Puzzle" (1925).
</item 6>

<item 7>
Frankie Darro
Frankie Darro (born Frank Johnson, Jr.

 December 22, 1917 – December 25, 1976) was an American actor and later in his career a stuntman.

 He began his career as a child actor in silent films, progressed to lead roles and co-starring roles in adventure, western, dramatic, and comedy films, and
later became a character actor and voice-over artist.

 He is known for his role as Lampwick, the unlucky boy turned into a donkey in Walt Disney's 2nd animated feature, "Pinocchio", which was originally released in
February 1940.
</item 7>

<item 8>
Underdog (film)
Underdog is a 2007 American family superhero comedy film based on the 1960s cartoon series of the same name.

 Directed by Frederik Du Chau and written by Joe Piscatella, Adam Rifkin, and Craig A. Williams, the film stars Jim Belushi, Peter Dinklage, John Slattery, and
Patrick Warburton with the voice talents of Jason Lee, Amy Adams, and Brad Garrett.

 Unlike the TV series, the Underdog character is portrayed as a regular dog rather than an anthropomorphic one.

 Underdog, voiced by Jason Lee, was played by a lemon beagle named Leo sporting a red sweater and a blue cape.

 The film grossed $65.3 million worldwide.
</item 8>

<item 9>
Mickey Mouse
Mickey Mouse is a funny animal cartoon character and the official mascot of The Walt Disney Company.

 He was created by Walt Disney and Ub Iwerks at the Walt Disney Studios in 1928.

 An anthropomorphic mouse who typically wears red shorts, large yellow shoes, and white gloves, Mickey has become one of the world's most recognizable
characters.
</item 9>

<item 10>
Bambi
Bambi is a 1942 American animated film directed by David Hand (supervising a team of sequence directors), produced by Walt Disney and based on the book "Bambi,
a Life in the Woods" by Austrian author Felix Salten.

 The film was released by RKO Radio Pictures on August 13, 1942, and is the fifth Disney animated feature film.
</item 10>

<item 11>
Off His Rockers
Off His Rockers is an animated short film produced by Walt Disney Feature Animation and released in 1992.

 It was released theatrically accompanying the film "Honey, I Blew Up the Kid".

 The film started as a side project of director Barry Cook, who, at the time, was working at Walt Disney Feature Animation Florida.

 Starting with a core of six people, the project ended up involving most of the Florida studio's staff of 73 (and some in California), all of whom "donated"
their time to the project beyond their official duties.
</item 11>

<item 12>
Winnie the Pooh (2011 film)
Winnie the Pooh is a 2011 American animated buddy musical comedy film produced by Walt Disney Animation Studios and released by Walt Disney Pictures.

 It is the 51st Disney animated feature film.

 Inspired by A. A. Milne's stories of the same name, the film is part of Disney's "Winnie the Pooh" franchise, the fifth theatrical "Winnie the Pooh" film
released, and Walt Disney Animation Studios' second adaptation of "Winnie-the-Pooh" stories.

 Jim Cummings reprises his vocal roles as Winnie the Pooh and Tigger, while series newcomers Travis Oates, Tom Kenny, Craig Ferguson, Bud Luckey, and Kristen
Anderson-Lopez provide the voices of Piglet, Rabbit, Owl, Eeyore, and Kanga, respectively.

 In the film, the aforementioned residents of the Hundred Acre Wood embark on a quest to save Christopher Robin from an imaginary culprit while Pooh deals with
a hunger for honey.
</item 12>

<item 13>
Walt Disney Studios Motion Pictures
Walt Disney Studios Motion Pictures (formerly Buena Vista Pictures Distribution and Buena Vista Film Distribution Company) is an American film distributor owned
by The Walt Disney Company.

 Established in 1953 as Buena Vista Film Distribution Company, the company handles theatrical distribution, marketing and promotion for films produced and
released by the Walt Disney Studios, including Walt Disney Pictures, Walt Disney Animation Studios, Pixar Animation Studios, DisneyToon Studios, Marvel Studios,
Lucasfilm, Disneynature, and Touchstone Pictures.

 The division took on its current name in late 2007, which before that had been Buena Vista Pictures Distribution since 1987.
</item 13>

<item 14>
Toy Story
Toy Story is a 1995 American computer-animated buddy comedy adventure film produced by Pixar Animation Studios for Walt Disney Pictures.

 The directorial debut of John Lasseter, "Toy Story" was the first feature-length computer-animated film and the first feature film produced by Pixar.

 Taking place in a world where anthropomorphic toys pretend to be lifeless whenever humans are present, the film's plot focuses on the relationship between
Woody, an old-fashioned pullstring cowboy doll (voiced by Tom Hanks), and Buzz Lightyear, an astronaut action figure (voiced by Tim Allen), as they evolve from
rivals competing for the affections of Andy, their owner, to friends who work together to be reunited with Andy as his family prepares to move to a new home.

 The screenplay was written by Joss Whedon, Andrew Stanton, Joel Cohen and Alec Sokolow, based on a story by Lasseter, Pete Docter, Stanton and Joe Ranft.

 The film features music by Randy Newman, and was executive-produced by Steve Jobs and Edwin Catmull.
</item 14>

<item 15>
The Apple Dumpling Gang (film)
The Apple Dumpling Gang is a 1975 American comedy-western film produced by Walt Disney Productions about a slick gambler named Russell Donovan (Bill Bixby) who
is duped into taking care of a group of orphans who eventually strike gold during the California Gold Rush.
</item 15>

<item 16>
The Little Mermaid: Ariel's Beginning
The Little Mermaid: Ariel's Beginning (also known as The Little Mermaid III) is a 2008 animated fantasy feature film produced by Walt Disney Pictures and
DisneyToon Studios, and the direct-to-video prequel to Disney's 1989 film "The Little Mermaid".

 Directed by Peggy Holmes, the film's story is set before the events of the 1989 film and the , where all music has been banned from the underwater kingdom of
Atlantica by King Triton, and his youngest daughter Ariel attempts to challenge this law.

 The film features the voices of Jodi Benson, Samuel E. Wright, Sally Field, and Jim Cummings.

 Walt Disney Studios Home Entertainment released the film on August 26, 2008.

 The animated by Toon City Animation, Inc., to Walt Disney Animation Australia by 2008, unit director Pieter Lommerse, workbook supervisor Stephen Lumley,
clean-up director David Hardy, inbetween director Miles Jenkinson, effects director Marvin Petilla, supervising color stylist Jenny North and Aaron Stannard.

 The film contradicts certain events of the television series, implying that it is an independent installment of Disney's "The Little Mermaid" franchise.
</item 16>

<item 17>
Buddy Baker (composer)
Norman Dale "Buddy" Baker (January 4, 1918 – July 26, 2002) was an American composer who, together with Paul J. Smith, scored many Disney films, such as "The
Apple Dumpling Gang" in 1975, "The Apple Dumpling Gang Rides Again" in 1979, "The Shaggy D.A." in 1976, "The Many Adventures of Winnie the Pooh" in 1977, and
"The Fox and the Hound" in 1981.
</item 17>

<item 18>
The Rescuers Down Under
The Rescuers Down Under is a 1990 American animated comedy-drama adventure film produced by Walt Disney Feature Animation and released by Walt Disney Pictures
on November 16, 1990.

 The 29th Disney animated feature film, the film is the sequel to the 1977 animated film "The Rescuers", which was based on the novels of Margery Sharp.

 Set in the Australian Outback, the film centers on Bernard and Bianca traveling to Australia to save a boy named Cody from a villainous poacher in pursuit of
an endangered bird of prey.
</item 18>

<item 19>
That Darn Cat!
That Darn Cat!

 is a 1965 American Walt Disney Productions thriller comedy film starring Hayley Mills (in her last of the six films she made for the Walt Disney Studios) and
Dean Jones (starring in his first film for Disney) in a story about bank robbers, a kidnapping and a mischievous cat.

 The film was based on the 1963 novel "Undercover Cat" by Gordon and Mildred Gordon and was directed by Robert Stevenson.

 The title song was written by the Sherman Brothers and sung by Bobby Darin.

 The 1997 remake includes a cameo appearance by Dean Jones.
</item 19>

<item 20>
Pinocchio (1940 film)
Pinocchio is a 1940 American animated musical fantasy film produced by Walt Disney Productions and based on the Italian children's novel "The Adventures of
Pinocchio" by Carlo Collodi.

 It was the second animated feature film produced by Disney, made after the success of "Snow White and the Seven Dwarfs" (1937).
</item 20>
=== END ITEM id=5ece55cc1e46a9ee ===

=== ITEM id=344916b05ddc24f1 ===
Gold sentences and facts:
Sentence 0: Bluebeard's Castle (Hungarian: A kékszakállú herceg vára ; literally: "The Blue-Bearded Duke's Castle") is a one-act opera by Hungarian composer Béla Bartók.
  Fact 0.0: Bluebeard's Castle is a one-act opera.
  Fact 0.1: Bluebeard's Castle is by Hungarian composer Béla Bartók.
  Fact 0.2: The Hungarian title of Bluebeard's Castle is A kékszakállú herceg vára.
  Fact 0.3: Literally, the Hungarian title means The Blue-Bearded Duke's Castle.
Sentence 1: Agrippina (HWV 6) is an "opera seria" in three acts by George Frideric Handel with a libretto by Cardinal Vincenzo Grimani.
  Fact 1.0: Agrippina (HWV 6) is an opera seria.
  Fact 1.1: Agrippina (HWV 6) has three acts.
  Fact 1.2: Agrippina (HWV 6) is by George Frideric Handel.
  Fact 1.3: Agrippina (HWV 6) has a libretto by Cardinal Vincenzo Grimani.

Retrieved items:
<item 1>
Senza sangue
Senza sangue (Without blood) an opera in one act by Péter Eötvös with a libretto by Mari Mezei.

 It is based on the second part of the novel of the same name by Alessandro Baricco and is intended to be performed jointly with Béla Bartók's one-act
"Bluebeard's Castle".

 The concert première was given by the Cologne Philharmonic Orchestra on 1 May 2015.

 It was premièred in full on 15 May 2016 at the Festival d'Avignon.

 It is his tenth opera.

 Anne Sofie von Otter, who gave the New York première with the New York Philharmonic, said: "“The piece is not at all easy for the two singers... [It’s] hard to
find the pitch; you have to work it into the voice, unless of course you happen to have perfect pitch, which I don’t."
</item 1>

<item 2>
Romolo ed Ersilia (Hasse)
Romolo ed Ersilia is an opera in three acts composed by Johann Adolph Hasse to an Italian-language libretto by Pietro Metastasio.

 The opera was commissioned by Empress Maria Theresa to celebrate the marriage of her son Leopold to Maria Luisa of Spain.

 The opera was first performed on 6 August 1765, the day after their wedding, in the court theatre of the Imperial Palace in Innsbruck.

 The opera received its first performance in modern times in 2011 during the Innsbruck Festival of Early Music.
</item 2>

<item 3>
One Act Play (band)
One Act Play is an instrumental rock, post-rock band from Dallas, Texas.

 Heavily influenced by and often compared to bands such as Mogwai, Explosions In The Sky, and The Cancer Conspiracy, One Act Play has been known for their
impassioned and diverse sound, from simple profound elements of post rock to off-the-wall psychedelic/progressive patterns.
</item 3>

<item 4>
Suor Angelica
Suor Angelica (Sister Angelica) is an opera in one act by Giacomo Puccini to an original Italian libretto by Giovacchino Forzano.

 It is the second opera of the trio of operas known as "Il trittico" ("Triptych").

 It received its world premiere at the Metropolitan Opera on December 14, 1918.
</item 4>

<item 5>
Arlecchino (opera)
Arlecchino, "oder Die Fenster" ("Harlequin, or The Windows", is a one-act opera with spoken dialog by Ferruccio Busoni, with a libretto in German, composed in
1913.

 He completed the music for the opera while living in Zurich in 1916.

 It is a number opera written in neo-classical style and includes ironic allusions to operatic conventions and situations typical of the late 18th and early
19th centuries.

 It even includes a parody of a duel.
</item 5>

<item 6>
The Padlock
The Padlock is a two-act 'afterpiece' opera by Charles Dibdin.

 The text was by Isaac Bickerstaffe.

 It debuted in 1768 at the Drury Lane Theatre in London as a companion piece to "The Earl of Warwick".

 It partnered other plays before a run of six performances in tandem with "The Fatal Discovery" by John Home.

 "The Padlock" was a success, largely due to Dibdin's portrayal of Mungo, a blackface caricature of a black servant from the West Indies.

 The company took the production to the United States the next year, where a portrayal by Lewis Hallam, Jr. as Mungo met with even greater accolades.

 The libretto was first published in London in 1768 (?)

 and in Dublin in 1775.

 The play remained in regular circulation in the U.S. as late as 1843.

 It was revived by the Old Vic Company in London and on tour in the UK in 1979 in a new orchestration by Don Fraser and played in a double-bill with Garrick's
"Miss In Her Teens".
</item 6>

<item 7>
Uncle Samuel
Uncle Samuel is a one-act comic opera with a libretto by Arthur Law and music by George Grossmith.

 It was first produced at the Opera Comique on 3 May 1881 to 8 October 1881, as companion piece to "Patience".

 The piece also toured from December 1887 to June 1888 as a companion piece to "H.M.S. Pinafore".
</item 7>

<item 8>
The Heiress (1786 play)
The Heiress is a comedy play by the British playwright and soldier John Burgoyne.

 The play debuted at the Drury Lane Theatre on 14 January 1786.

 It concerns the engagement of Lord Gayville to Miss Alscrip, a fashionable woman he believes to be an heiress.

 Gayville later discovers that the woman who really stands to inherit the fortune is his true love Miss Clifford.

 The play was an enormous success, running for 31 performances in its initial season and being revived again the following year.

 The play was initially anonymous, but Burgoyne was soon widely reported to be the author and he acknowledged this after the play's debut.
</item 8>

<item 9>
The Consul
The Consul is an opera in three acts with music and libretto by Gian Carlo Menotti, his first full-length opera.
</item 9>

<item 10>
Armand Castelmary
Armand Castelmary, real name Comte Armand de Castan, born Toulouse 16 August 1834, died New York City 10 February 1897, was a French operatic bass.

 He created roles in three major premieres at the Paris Opera – Don Diego in "L'Africaine" by Meyerbeer (1865), the Monk in Verdi's "Don Carlos" (1867), and
Horatio in Ambroise Thomas's "Hamlet" (1868).

 Castelmary also appeared at opera houses in England and the United States, and died onstage at the Metropolitan Opera House, New York, during a performance of
"Martha" by Friedrich von Flotow.
</item 10>

<item 11>
Agrippina (opera)
Agrippina (HWV 6) is an "opera seria" in three acts by George Frideric Handel with a libretto by Cardinal Vincenzo Grimani.

 Composed for the 1709–10 Venice "Carnevale" season, the opera tells the story of Agrippina, the mother of Nero, as she plots the downfall of the Roman Emperor
Claudius and the installation of her son as emperor.

 Grimani's libretto, considered one of the best that Handel set, is an "anti-heroic satirical comedy", full of topical political allusions.

 Some analysts believe that it reflects Grimani's political and diplomatic rivalry with Pope Clement XI.
</item 11>

<item 12>
Bluebeard's Castle
Bluebeard's Castle (Hungarian: A kékszakállú herceg vára ; literally: "The Blue-Bearded Duke's Castle") is a one-act opera by Hungarian composer Béla Bartók.

 The libretto was written by Béla Balázs, a poet and friend of the composer, and is written in Hungarian, based on the French literary tale "La Barbe bleue" by
Charles Perrault.

 The opera lasts only a little over an hour and there are only two singing characters onstage: Bluebeard ("Kékszakállú "), and his new wife Judith ("Judit " );
the two have just eloped and Judith is coming home to Bluebeard's castle for the first time.
</item 12>

<item 13>
Daphne (opera)
Daphne, Op.

82, is an opera in one act by Richard Strauss, subtitled "Bucolic Tragedy in One Act".

 The German libretto was by Joseph Gregor.

 The opera is based loosely on the mythological figure Daphne from Ovid's "Metamorphoses" and includes elements taken from "The Bacchae" by Euripides.

 The opera premiered at the Semperoper in Dresden on 15 October 1938, originally intended as a double bill with Strauss' "Friedenstag", but as the scale of
"Daphne" grew, that idea was abandoned.

 The conductor of the first performance was Karl Böhm, to whom the opera was dedicated.
</item 13>

<item 14>
Orfeo ed Euridice
Orfeo ed Euridice (French version: Orphée et Eurydice ; English: "Orpheus and Eurydice") is an opera composed by Christoph Willibald Gluck based on the myth of
Orpheus, set to a libretto by Ranieri de' Calzabigi.

 It belongs to the genre of the "azione teatrale", meaning an opera on a mythological subject with choruses and dancing.

 The piece was first performed at the Burgtheater in Vienna on 5 October 1762 in the presence of Empress Maria Theresa.

 "Orfeo ed Euridice" is the first of Gluck's "reform" operas, in which he attempted to replace the abstruse plots and overly complex music of "opera seria" with
a "noble simplicity" in both the music and the drama.
</item 14>

<item 15>
L'Arlésienne (Bizet)
Georges Bizet composed L'Arlésienne as incidental music to Alphonse Daudet's play of the same name, usually translated as "The Girl from Arles".

 It was first performed on 1 October 1872 at the Vaudeville Theatre (now a cinema known as the Gaumont Opéra).

 Bizet's music consists of 27 numbers (some only a few bars) for voice, chorus, and small orchestra, ranging from short solos to longer entr'actes. Bizet
himself played the harmonium backstage at the premiere performance.
</item 15>

<item 16>
Das geheime Königreich
Das geheime Königreich ("The Secret Kingdom") is an opera in one act with words and music by Ernst Krenek, his Op.

 50 and the second of three one-acters (with "Der Diktator" and "Schwergewicht, oder Die Ehre der Nation") which premiered on 6 May 1928 at the Hessisches
Staatstheater Wiesbaden as part of the Mai-Festwoche Wiesbaden.

 It is subtitled "Märchenoper in 1 Akt " (fairy-tale opera in one act) and has been called a satirical fairy-tale opera.
</item 16>

<item 17>
Lucrezia Borgia (play)
Lucrezia Borgia (French: "Lucrèce Borgia" ) is an 1833 play by the French writer Victor Hugo.

 It is a historical work portraying the Renaissance-era Italian aristocrat Lucrezia Borgia.

 The play (along with "Angelo, Tyrant of Padua") is believed to have been a major influence on Oscar Wilde's "The Duchess of Padua" (1891).
</item 17>

<item 18>
The Spectre Knight
The Spectre Knight is a one-act "fanciful operetta" with a libretto by James Albery and music by Alfred Cellier.

 It was first performed on 9 February 1878 at the Opera Comique by the Comedy Opera Company as a companion piece to "The Sorcerer".

 The piece continued to run until 23 March 1878 and was revived by the company from 28 May 1878 to 10 August 1878 as a companion piece to "H.M.S. Pinafore".

 The piece had a run in New York in 1880 and was toured in Britain and America.
</item 18>

<item 19>
Bernhard Bötel
His stage repertoire included Belmonte in Wolfgang Amadeus Mozart's "Die Entführung aus dem Serail", Chapelou in Adolphe Adam's "Le postillon de Lonjumeau",
Count Almaviva in Gioachino Rossini's "The Barber of Seville", Daniel in Franz Lehár's "The Merry Widow", the Duke of Mantua in Giuseppe Verdi's "Rigoletto",
Gabriel von Eisenstein in Johann Strauss II's "Die Fledermaus", Indigo in Strauss' "Indigo und die vierzig Räuber", Jeník in Bedřich Smetana's "The Bartered
Bride", Paolino in Domenico Cimarosa's "Il matrimonio segreto", Pâris in Jacques Offenbach's "La belle Hélène", Pietro in Franz von Suppé's "Boccaccio", and
Wilhelm Meister in Ambroise Thomas' "Mignon".
</item 19>

<item 20>
The Carp (opera)
The Carp is a one-act comic opera (styled "a whimsicality") with a libretto by Frank Desprez and music by Alfred Cellier.

 It was first produced at the Savoy Theatre from 13 February 1886 to 19 January 1887, as a companion piece to "The Mikado".

 It was then revived as companion to "Ruddigore" from 21 February 1887 to 5 November 1887.

 The piece also toured throughout 1888.
</item 20>
=== END ITEM id=344916b05ddc24f1 ===

=== ITEM id=1d638c0ed5dfc0a8 ===
Gold sentences and facts:
Sentence 0: A regulatory site ( also known as an `` allosteric site '' ) is a site on an allosteric protein to which a modulator molecule ( or allosteric regulator ) binds . This ligand - binding site on a receptor or enzyme is distinct from the active site . Allosteric modulators alter enzyme activity by binding to the regulatory site . Some allosteric regulators activate enzymes , while others inhibit them . The working hypothesis is that when allosteric regulators bind to the regulatory site , the protein undergoes conformational changes which changes the enzyme 's activity .
  Fact 0.0: A regulatory site is also known as an allosteric site.
  Fact 0.1: A regulatory site is a site on an allosteric protein.
  Fact 0.2: A modulator molecule binds to a regulatory site on an allosteric protein.
  Fact 0.3: A modulator molecule is also known as an allosteric regulator.
  Fact 0.4: The ligand-binding site on a receptor or enzyme is distinct from the active site.
  Fact 0.5: Allosteric modulators alter enzyme activity by binding to the regulatory site.
  Fact 0.6: Some allosteric regulators activate enzymes.
  Fact 0.7: Other allosteric regulators inhibit enzymes.
  Fact 0.8: The working hypothesis is that when allosteric regulators bind to the regulatory site, the protein undergoes conformational changes.
  Fact 0.9: The working hypothesis is that these conformational changes change the enzyme's activity.

Retrieved items:
<item 1>
ATP synthase
ATP synthase - wikipedia ATP synthase Jump to : navigation , search ATP Synthase Molecular model of ATP synthase determined by X-ray crystallography . Stator is
not shown here . Identifiers EC number 3.6. 3.14 CAS number 9000 - 83 - 3 Databases IntEnz IntEnz view BRENDA BRENDA entry ExPASy NiceZyme view KEGG KEGG entry
MetaCyc metabolic pathway PRIAM profile PDB structures RCSB PDB PDBe PDBsum Gene Ontology AmiGO / QuickGO ( show ) Search PMC articles PubMed articles NCBI
proteins ATP synthase is an enzyme that creates the energy storage molecule adenosine triphosphate ( ATP ) . ATP is the most commonly used `` energy currency ''
of cells for most organisms . It is formed from adenosine diphosphate ( ADP ) and inorganic phosphate ( P ) .
</item 1>

<item 2>
ATP synthase
Depiction of ATP synthase using the chemiosmotic proton gradient to power ATP synthesis through oxidative phosphorylation . In the 1960s through the 1970s ,
Paul Boyer , a UCLA Professor , developed the binding change , or flip - flop , mechanism theory , which postulated that ATP synthesis is dependent on a
conformational change in ATP synthase generated by rotation of the gamma subunit . The research group of John E. Walker , then at the MRC Laboratory of
Molecular Biology in Cambridge , crystallized the F catalytic - domain of ATP synthase . The structure , at the time the largest asymmetric protein structure
known , indicated that Boyer 's rotary - catalysis model was , in essence , correct . For elucidating this , Boyer and Walker shared half of the 1997 Nobel
Prize in Chemistry . The crystal structure of the F showed alternating alpha and beta subunits ( 3 of each ) , arranged like segments of an orange around a
rotating asymmetrical gamma subunit .
</item 2>

<item 3>
Regulatory site
Regulatory site - Wikipedia Regulatory site Jump to : navigation , search It has been suggested that this article be merged with Allosteric regulation . (
Discuss ) Proposed since October 2017 . This article does not cite any sources . Please help improve this article by adding citations to reliable sources .
Unsourced material may be challenged and removed . ( December 2009 ) ( Learn how and when to remove this template message ) A regulatory site ( also known as an
`` allosteric site '' ) is a site on an allosteric protein to which a modulator molecule ( or allosteric regulator ) binds . This ligand - binding site on a
receptor or enzyme is distinct from the active site . Allosteric modulators alter enzyme activity by binding to the regulatory site . Some allosteric regulators
activate enzymes , while others inhibit them . The working hypothesis is that when allosteric regulators bind to the regulatory site , the protein undergoes
conformational changes which changes the enzyme 's activity . This biochemistry article is a stub . You can help Wikipedia by expanding it .
</item 3>

<item 4>
ATP synthase
Jump up ^ Ahmad Z , Okafor F , Laughlin TF . `` Role of Charged Residues in the Catalytic Sites of Escherichia coli ATP Synthase '' . Journal of Amino Acids.
2011 : 785741 . doi : 10.4061 / 2011 / 785741 . PMID 22312470 . Jump up ^ Devenish RJ , Prescott M , Roucou X , Nagley P ( May 2000 ) . `` Insights into ATP
synthase assembly and function through the molecular genetic manipulation of subunits of the yeast mitochondrial enzyme complex '' . Biochimica et Biophysica
Acta. 1458 ( 2 -- 3 ) : 428 -- 42 . doi : 10.1016 / S0005 - 2728 ( 00 ) 00092 - X . PMID 10838056 . Jump up ^ Kabaleeswaran V , Puri N , Walker JE , Leslie AG ,
Mueller DM ( November 2006 ) . `` Novel features of the rotary catalytic mechanism revealed in the structure of yeast F ATPase '' .
</item 4>

<item 5>
ATP synthase is a rotary molecular machine in mitochondrial and thylakoid membranes. Its membrane-embedded F₀ region conducts protons, rotating a c-ring and
central γ-stalk; the soluble F₁ region contains alternating α and β subunits, with three catalytic β sites. Rotation drives β sites through loose, tight, and
open conformations, enabling ADP and phosphate to form and release ATP. A peripheral stalk prevents the catalytic head from rotating. The process can reverse,
</item 5>

<item 6>
ATP synthase
10180 . PMC 4718723 . PMID 26439008 . Jump up ^ Goodsell D ( December 2005 ) . `` ATP Synthase '' . Molecule of the Month . RCSB PDB . doi : 10.2210 / rcsb_pdb
/ mom_2005_12 . ^ Jump up to : Velours J , Paumard P , Soubannier V , Spannagel C , Vaillier J , Arselin G , Graves PV ( May 2000 ) . `` Organisation of the
yeast ATP synthase F ( 0 ) : a study based on cysteine mutants , thiol modification and cross-linking reagents '' . Biochimica et Biophysica Acta. 1458 ( 2 -- 3
) : 443 -- 56 . doi : 10.1016 / S0005 - 2728 ( 00 ) 00093 - 1 . PMID 10838057 . Jump up ^ Fernandez Moran H , Oda T , Blair PV , Green DE ( July 1964 ) .
</item 6>

<item 7>
Regulatory site
This biochemistry article is a stub . You can help Wikipedia by expanding it . Retrieved from ``
https://en.wikipedia.org/w/index.php?title=Regulatory_site&oldid=807494796 '' Categories : Protein structure Biochemistry stubs Hidden categories : Articles to
be merged from October 2017 All articles to be merged Articles lacking sources from December 2009 All articles lacking sources All stub articles Talk About
Wikipedia Add links This page was last edited on 28 October 2017 , at 09 : 38 . About Wikipedia
</item 7>

<item 8>
ATP synthase
5.5 - 6 : Polymerization motors Dynamin Tubulin Enzymes Activity Active site Binding site Catalytic triad Oxyanion hole Enzyme promiscuity Catalytically perfect
enzyme Coenzyme Cofactor Enzyme catalysis Regulation Allosteric regulation Cooperativity Enzyme inhibitor Classification EC number Enzyme superfamily Enzyme
family List of enzymes Kinetics Enzyme kinetics Eadie -- Hofstee diagram Hanes -- Woolf plot Lineweaver -- Burk plot Michaelis -- Menten kinetics Types EC1
Oxidoreductases ( list ) EC2 Transferases ( list ) EC3 Hydrolases ( list ) EC4 Lyases ( list ) EC5 Isomerases ( list ) EC6 Ligases ( list ) Molecular and
Cellular Biology portal Retrieved from `` https://en.wikipedia.org/w/index.php?title=ATP_synthase&oldid=821081799 '' Categories : Enzymes Cellular respiration
Photosynthesis EC 3.6.
</item 8>

<item 9>
ATP synthase is a conserved, reversible rotary enzyme: proton flow through membrane-embedded F₀ rotates a c-ring and central stalk, driving F₁’s three catalytic
β sites through conformations that synthesize ATP; ATP hydrolysis can instead generate a proton gradient. It functions in mitochondria, bacteria and
chloroplasts. Research covers its evolution, assembly, structure, catalytic residues, oligomycin sensitivity and rotary mechanism, including high-resolution
bovine structures. The material also
</item 9>

<item 10>
The cited research covers ATP synthase’s oligomycin sensitivity, H⁺-ATPases, mitochondrial structures revealed by cryo-EM, and the atomic model of its dimeric
Fₒ region. It also examines cooperative catalytic sites, supporting an alternating three-site model, and explains the enzyme’s rotary mechanism.
</item 10>

<item 11>
A regulatory, or allosteric, site is a protein location separate from its active site where a modulator binds. Binding can change the protein’s shape and enzyme
activity, either activating or inhibiting it. The article is an unsourced stub and has been proposed for merger with “Allosteric regulation.”
</item 11>

<item 12>
ATP synthase
`` Atomic model for the dimeric FO region of mitochondrial ATP synthase '' . Science . 358 ( 6365 ) : 936 -- 40 . doi : 10.1126 / science. aao4815 . PMID
29074581 . Jump up ^ Gresser MJ , Myers JA , Boyer PD ( October 1982 ) . `` Catalytic site cooperativity of beef heart mitochondrial F adenosine triphosphatase
. Correlations of initial velocity , bound intermediate , and oxygen exchange measurements with an alternating three - site model '' . The Journal of Biological
Chemistry . 257 ( 20 ) : 12030 -- 8 . PMID 6214554 . Jump up ^ Nakamoto RK , Baylis Scanlon JA , Al - Shawi MK ( August 2008 ) . `` The rotary mechanism of the
ATP synthase '' . Archives of Biochemistry and Biophysics. 476 ( 1 ) : 43 -- 50 . doi : 10.1016 / j. abb. 2008.05. 004 . PMC 2581510 .
</item 12>

<item 13>
ATP synthase
Simplified model of F F - ATPase alias ATP synthase of E. coli . Subunits of the enzyme are labeled accordingly . Rotation engine of ATP synthase . Located
within the thylakoid membrane and the inner mitochondrial membrane , ATP synthase consists of two regions F and F. F causes rotation of F and is made of c -
ring and subunits a , b , d , F6. F is made of α , β , γ , δ ( \ displaystyle \ alpha , \ beta , \ gamma , \ delta ) subunits . F has a water soluble par that
can hydrolyze ATP . F on the other hand has mainly hydrophobic regions . F F creates a pathway for protons movement across the membrane . F region ( edit ) The
F portion of ATP synthase is hydrophilic and responsible for hydrolyzing ATP . Subunits α ( \ displaystyle \ alpha ) and β ( \ displaystyle \ beta ) make a
hexamer with 6 binding sites . Three of them are catalytically inactive and they bind ADP . Other three subunits catalyze the ATP synthesis .
</item 13>

<item 14>
ATP synthase
Proton and Sodium translocating F - type , V - type and A-type ATPases in OPM database The Nobel Prize in Chemistry 1997 to Paul D. Boyer and John E. Walker for
the enzymatic mechanism of synthesis of ATP ; and to Jens C. Skou , for discovery of an ion - transporting enzyme , Na + , K + - ATPase . Harvard Multimedia
Production Site -- Videos -- ATP synthesis animation David Goodsell : `` ATP Synthase - Molecule of the Month '' Membrane transport protein : ion pumps ,
ATPases / ATP synthase ( TC 3A2 - 3A3 ) F - , V - , and A-type ATPase ( 3. A.
</item 14>

<item 15>
The cited studies examine ATP synthase evolution, including gene duplication, changes in H⁺/ATP coupling, and reversals between ATPase and synthase functions.
Other work investigates catalytic-site charged residues in *E. coli*, yeast mitochondrial enzyme assembly and function, and the rotary mechanism and
architecture of F-type ATP synthases. Structural studies report bovine mitochondrial F₁-ATPase at 2.8 Å resolution and its central stalk at 2.4 Å.
</item 15>

<item 16>
The excerpt cites research on ATP synthase, including a study of bovine mitochondrial F₁-ATPase with nucleotides bound at all three catalytic sites and its
implications for rotary catalysis. It recommends Nick Lane’s *The Vital Question* and an illustrated lecture by Antony Crofts. It also links ATP synthase to
polymerization motors and lists related enzyme topics, including catalysis, regulation, classification, and kinetics.
</item 16>

<item 17>
ATP synthase is reversible: fermenting bacteria can hydrolyze ATP to create a proton gradient that powers flagella and nutrient transport, while respiring
bacteria use the electron-transport-chain proton motive force to make ATP through oxidative phosphorylation. In mitochondria, the enzyme sits in the inner
membrane, with its F₁ part facing the matrix. It likely evolved early through the association of two independent modules, and its structure and activity are
conserved across life.
</item 17>

<item 18>
ATP synthase
The cryo - EM model of ATP synthase suggests that the peripheral stalk is a flexible structure that wraps around the complex as it joins F to F. Under the right
conditions , the enzyme reaction can also be carried out in reverse , with ATP hydrolysis driving proton pumping across the membrane . The binding change
mechanism involves the active site of a β subunit 's cycling between three states . In the `` loose '' state , ADP and phosphate enter the active site ; in the
adjacent diagram , this is shown in pink . The enzyme then undergoes a change in shape and forces these molecules together , with the active site in the
resulting `` tight '' state ( shown in red ) binding the newly produced ATP molecule with very high affinity . Finally , the active site cycles back to the open
state ( orange ) , releasing ATP and binding more ADP and phosphate , ready for the next cycle of ATP production . Physiological role ( edit ) Like other
enzymes , the activity of F F ATP synthase is reversible .
</item 18>

<item 19>
ATP synthase
`` Partial resolution of the enzymes catalyzing oxidative phosphorylation. 8 . Properties of a factor conferring oligomycin sensitivity on mitochondrial
adenosine triphosphatase '' . The Journal of Biological Chemistry . 241 ( 10 ) : 2461 -- 6 . PMID 4223640 . Jump up ^ Mccarty RE ( November 1992 ) . `` A plant
biochemist 's view of H + - ATPases and ATP synthases `` . The Journal of Experimental Biology . 172 ( Pt 1 ) : 431 -- 441 . PMID 9874753 . Jump up ^ PDB : 5ARA
​ ; Zhou A , Rohou A , Schep DG , Bason JV , Montgomery MG , Walker JE , Grigorieff N , Rubinstein JL ( October 2015 ) . `` Structure and conformational states
of the bovine mitochondrial ATP synthase by cryo - EM '' . eLife. 4 : e10180 . doi : 10.7554 / eLife. 10180 . PMC 4718723 . PMID 26439008 .
</item 19>

<item 20>
The Wikipedia article “Regulatory site” is a biochemistry stub categorized under protein structure. It was marked for merging in October 2017 and lacks sources;
the page was last edited on October 28, 2017.
</item 20>
=== END ITEM id=1d638c0ed5dfc0a8 ===
