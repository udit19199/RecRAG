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

=== ITEM id=90d8a5aa4c0c8f76 ===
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
In *Batman: Knightfall* (art by Mike Gustovich), Bruce renews his partnership with Tim after the Arkham prison break and gives Dick Grayson the Batman mantle
while reassessing his lost aura of invincibility. This launches the *Prodigal* storyline, reflecting Dick’s role as Bruce’s adopted son. Commissioner Gordon
remains wary: he recognizes Dick is not the original Batman and, after Jean-Paul’s willingness to kill, trusts the person—not merely the costume.
</item 1>

<item 2>
Batman: Knightfall
When Bruce finally returns for good , he wears a sturdier , all - black Batsuit made of Kevlar ( inspired by the costume of the Tim Burton Batman films ) , and
drives a new , state - of - the - art Batmobile . He fights former Soviet agents Colonel Vega ( who teamed with Asp in `` Knightquest : The Search '' ) ,
KGBeast , and Dark Rider , in order to foil a plot to nuke Gotham City with a device the size and shape of a baseball . ( Troika is the Russian word for `` trio
'' . ) The saga also shows how Batman makes changes to his life as Bruce Wayne , his relationships with his `` family '' , plans to live without Alfred , and
copes with the decision of making Jean - Paul his replacement . Nightwing : Alfred 's return ( edit ) A one - shot that features the return of Alfred after his
resignation during `` KnightQuest : The Search '' . It has Nightwing going to England in order to track Alfred down . Azrael ( edit ) Main article : Azrael (
comic book ) A new series following Jean - Paul Valley was begun in April 1995 , titled Azrael .
</item 2>

<item 3>
Batman: Knightfall
Art by Mike Gustovich . Bruce reaffirms his partnership with Tim , resolving the tension caused by Bruce 's unwillingness to accept help during the Arkham
prison break . Bruce passes the mantle of Batman to Grayson so he can re-evaluate what it will take to restore his aura of invincibility . This begins the
Prodigal storyline , a reference to Dick Grayson essentially being Bruce 's prodigal son ; Bruce had adopted Dick after his parents were murdered . Because of
the events of the entire arc , considerable time passes before Commissioner Gordon restores his trust in the idea of a Batman working for good . Gordon can tell
that he is not looking at the original Batman ( based on Jean - Paul 's costume and Dick 's height , and the fact that Jean - Paul was more than ready to kill
people ) , and he refuses to place blind trust in a costume after spending so long learning to trust the man .
</item 3>

<item 4>
Batman: Knightfall
In the climax to Year One of Injustice : Gods Among Us , Superman confronts Batman in the Batcave as Batman is downloading the formula to a pill that can grant
the user superhuman strength and durability , stolen from the Fortress of Solitude . While Superman does not want to kill Batman , he chooses to paralyze him by
breaking his back in a similar fashion to Bane ( albeit by standing on Batman 's back instead of slamming him over his knee as Bane did ) . This puts Batman out
of commission for much of Year Two as he heals . Reception ( edit ) IGN Comics # 15 ranked Batman : Knightfall Part One - Broken Bat on a list of the 25
greatest Batman graphic novels , saying : `` What makes ' Knightfall , Part One ' so memorable is not the actually snapping of Batman 's back . It 's the quick
fall into despair that proves most shocking . The ending is a foregone conclusion as Batman is worn down both physically and mentally . The Batman 's spirit is
broken before his vertebrae and that 's a feat you 'll never see accomplished anywhere else . ''
</item 4>

<item 5>
Batman: Knightfall
Returning to Gotham , Bruce meets with Tim . Even though Jean - Paul disobeyed Bruce 's order to refrain from attacking Bane , Bruce is sufficiently impressed
with Jean - Paul 's results . Bruce decides to retire and allow Jean - Paul to continue as Batman . But when Robin tells Bruce of the circumstances surrounding
Abattoir 's death , Bruce sneaks into the Batcave and demands that Jean - Paul step down . Jean - Paul refuses and tells Bruce to leave the cave and never come
back . To rehabilitate his skills due to his lost reflexes after so long out of action , Bruce asks the famed assassin Lady Shiva to retrain him ( using a mask
to conceal his identity and arguing that she will do it for the same reason that she does anything ; it might be interesting ) . Instead , Shiva pits Bruce
against several vengeful expert martial artists , having killed their master while wearing a distinctive tengu mask that carries a motif of a bat that she
subsequently gives to Batman . Shiva 's caveat is that these attacks will continue indefinitely until Bruce Wayne breaks his vow to never kill .
</item 5>

<item 6>
The 1993–94 *Knightfall* saga has Bane exhaust Bruce Wayne by unleashing Arkham’s inmates, then break his back and seize control of Gotham. Bruce appoints
Jean-Paul Valley (Azrael) as Batman; increasingly governed by assassin conditioning, Jean-Paul becomes violent, lets Abattoir’s captive die, and loses Robin and
Commissioner Gordon’s trust. After recovering and training with Lady Shiva, Bruce defeats Jean-Paul, who leaves Gotham. In *Prod
</item 6>

<item 7>
Batman: Knightfall
After this encounter , Bane 's men assault Batman before he himself makes his move and attacks him at Wayne Manor , his home as his alter - ego -- by this time
; Bane had deduced the secret identity of Batman . The fight between Bruce Wayne and Bane is detailed in Batman # 497 . By this time , Batman is so exhausted
from the exertion of catching the escaped criminals that he can not even defend himself ; Bane beats him mercilessly before breaking Wayne 's back over his knee
inside the Batcave below the manor , symbolically `` breaking '' Batman . Bane takes the grievously - wounded Wayne ( still costumed in the Batman outfit )
downtown to Gotham Square and throws him from a rooftop to demonstrate his superiority to the populace . Quick action by Robin and Alfred spares Batman 's life
, but at great cost - he is left a paraplegic . With Batman incapacitated , Bane assumes control of Gotham City 's underworld and takes over several illegal
operations within it . After his defeat , Bruce Wayne enlists the aid of Dr.
</item 7>

<item 8>
Batman: Knightfall
It consists of a trilogy of storylines that ran from 1993 to 1994 , consisting of `` Knightfall '' , `` Knightquest '' , and `` KnightsEnd '' . The story takes
place over approximately six months . Bruce Wayne ( Batman ) suffers burnout and is systematically assaulted and crippled by a `` super steroid '' - enhanced
genius named Bane . Wayne is replaced as Batman by an apprentice named Jean - Paul Valley ( a.k.a. Azrael ) , who becomes increasingly violent and unstable ,
tarnishing Batman 's reputation . Eventually , Wayne is healed through paranormal means , and reclaims his role as Batman . `` Knightfall '' resulted in long -
term ramifications for the Batman continuity , as Batman 's trust from the police , the public , and fellow superheroes had to be rebuilt , due to Azrael 's
violence . Additionally , Wayne realizes the peril and burden of attempting to work in solitude , leading to the eventual creation of the modern incarnation of
the Batman family . The events of Knightfall also led to the resignation of Wayne 's loyal butler , Alfred Pennyworth .
</item 8>

<item 9>
After recovering through training with Lady Shiva, Bruce resumes as Batman and, with Robin and Nightwing, tracks Jean-Paul Valley to Selkirk’s penthouse, where
Catwoman is also seeking a neural device for her paraplegic friend. A battle ends with Selkirk’s helicopter crashing and Jean-Paul falling into the river; Bruce
and Catwoman save Selkirk, convincing her Batman has returned. Jean-Paul’s trap destroys the Batmobile, but Bruce survives. Night
</item 9>

<item 10>
Batman: Knightfall
Television ( edit ) The Flash alluded to Knightfall in the episode `` Enter Zoom . '' The Flash 's enemy Zoom overpowers Barry in their battle and breaks his
back . He then goes to Central City News and the police department holding Barry 's broken body while taunting Central City of his victory similar to what Bane
did to Batman . After Zoom escapes , Barry 's accelerated healing allows him to heal from his damaged back , although he takes some time to recover from the
psychological effects of the beating . Animation ( edit ) The character Bane was quickly added to the roster of villains in Batman : The Animated Series . He
appeared in the episode `` Bane '' as an assassin rather than the mastermind as he was in the comics . He was hired by the mobster Rupert Thorne to eliminate
Batman , and in turn by Thorne 's moll to eliminate Thorne afterwards . Bane eventually fought Batman on board a boat ( where Robin had been kidnapped and tied
up ) , but before he could break his back as he did in the comics , Batman thrusts a crumpled batarang into the controls that inject Bane with Venom .
</item 10>

<item 11>
Despite worsening exhaustion, Batman continues fighting Gotham’s criminals while Bane studies his limits and secretly deduces his identity. After Batman is worn
down, Bane attacks him at Wayne Manor, breaks his back in the Batcave, and displays his injured body publicly. Robin and Alfred save Bruce, who is left
paraplegic; Bane takes control of Gotham’s underworld. IGN praised the story’s portrayal of Batman’s spirit breaking before his body. Knightfall also inspired
references and adaptations in *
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
During the breakout at Arkham Asylum , Batman and Robin both wear a black arm band with the S - shield engraved on it . The two stories involved DC Comics 's
most prominent characters . Similar stories followed for Green Lantern , Wonder Woman , Aquaman , and Green Arrow , with Green Lantern Hal Jordan being driven
insane and replaced with Kyle Rayner , a new Wonder Woman being appointed by Hippolyta , Aquaman losing his hand , and Green Arrow dying in a plane crash as his
long - lost son took over the role . In the opening of the novelisation , KnightFall , Dennis O'Neil stated that part of the reason `` Knightfall '' was written
was due to the recent popularity of more `` ruthless '' heroes such as the Terminator and James Bond in films , as editors were starting to wonder if readers
would prefer a Batman who was willing to kill his opponents . During DC vs. Marvel , Bane attempts to break Captain America 's back in a fight in a similar
maneuver , but is caught off - guard when Captain America 's shield returns to its owner to strike Bane in the back of the head and knock him out .
</item 13>

<item 14>
Batman: Knightfall
Bruce then opens a hatch to the outside , which covered the very hole he fell into as a child , allowing sunlight to enter the night lenses in Jean - Paul 's
helmet . After being momentarily blinded , Jean - Paul removes his cowl , sees Bruce standing over him in the original Batman costume and concedes defeat ,
saying `` You are the Batman ... You 've always been the Batman ... and I am nothing ... '' Bruce comforts Jean - Paul , who leaves to wander the streets of
Gotham , homeless and destitute . Bruce decides not to take Jean - Paul to the police because it was his decision to make Jean - Paul the Batman , leading to
his subsequent breakdown . `` KnightsEnd '' was collected into a trade paperback about a year later . Originally released as Batman : KnightsEnd , recent
editions retitled it as Knightfall Volume 3 . Aftermath ( edit ) `` Prodigal '' ( edit ) Dick Grayson assuming the role of Batman during the `` Prodigal ''
storyline from Batman # 513 ( Dec. 1994 ) , a homage to Dick 's first appearance as Robin in Detective Comics # 38 ( 1940 ) . Art by Mike Gustovich .
</item 14>

<item 15>
Bruce defeats Jean-Paul by exposing his helmet’s night lenses to sunlight through the childhood fall-site hatch. Jean-Paul concedes Bruce is the true Batman and
leaves Gotham homeless; Bruce comforts him and accepts responsibility for his breakdown rather than involving police. “KnightsEnd” was later collected and
retitled *Knightfall* Vol. 3. In “Prodigal,” Dick Grayson briefly becomes Batman. The saga falls around Batman’s tenth or eleventh career year, shortly after
Tim Drake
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
After his defeat , Bruce Wayne enlists the aid of Dr. Shondra Kinsolving to rehabilitate him and asks Jean - Paul Valley to take up the mantle of Batman so that
Gotham has a protector . Tim Drake argues with Bruce to allow Dick Grayson ( the former Robin and then - current Nightwing ) to become Batman , as he is more
experienced and mentally competent . Bruce replies that Grayson has his own responsibilities and would only take up the mantle of the Bat reluctantly ( Dick
later expressed resentment at not being asked to stand in as Batman ) . Bruce 's rationale for this decision is revealed in later issues - secretly , he does
not want Dick to have to face Bane , as he knows Dick 's character will compel him to try . Indeed , Bruce gives Jean - Paul strict orders never to engage Bane
in combat -- and when Jean - Paul does face Bane , only his modified gloves save Jean - Paul from being thrown to his death .
</item 17>

<item 18>
Batman: Knightfall
It also includes a selection of challenge maps featuring characters and enemies from the storyline . Bane makes reference to `` breaking the bat '' on a few
occasions and in multiplayer , Bane can perform the backbreaker to instantly kill Batman or Robin . In Batman : Arkham Knight , Azrael appears in a sidequest in
which he expresses his interest in becoming Batman 's successor ( though this is the Michael Lane version ) , referencing Azrael replacing Batman in the
Knightfall storyline . In the game 's ending , Batman activates the Knightfall protocol after Scarecrow reveals to the world he 's Bruce Wayne . He is
supposedly killed when he arrives home and Wayne Manor explodes ( though a likely scenario is that he faked his death ) and a new Batman emerged protecting
Gotham 's streets afterwards . Whether this is Bruce or a successor is never shown .
</item 18>

<item 19>
Batman: Knightfall
This action caused a rapid and uncontrollable feed into Bane 's body before Batman pulls out the tube , stopping a fatal overdose of the drug . The Knightfall
saga was loosely adapted in The Batman episode Traction . In this version , Bane lures the Batman into a trap . Batman overpowers Bane in his normal form , but
when Bane unleashed his more bestial side , he severely injures Batman and breaks his back off screen . Believing him to be dead , Bane attempts to take over
Gotham City . Three weeks after crippling Batman , Bane goes on a rampage through Gotham and knocks out Detective Ellen Yin . As he prepares to kill her ,
Batman interferes wearing a new mechanical Batsuit and battles Bane . As Bane attempts to unmask Batman and kill him , Batman uses an electrical wire and knocks
out Bane with it . Film ( edit ) In Justice League : Doom , Bane makes reference to the storyline when he confronts Bruce Wayne above his parents ' empty graves
, stating : `` When we fought before , I broke the bat . Today ... I break the man . ''
</item 19>

<item 20>
Batman: Knightfall
`` Prodigal '' was utilized as a way of tying up the numerous loose ends that `` Knightfall '' left , with Killer Croc , the Ventriloquist , the Ratcatcher and
Two - Face , along with many other , less notorious escaped inmates being returned to prison . In doing so , Dick avenges his worst mistake from his days as
Robin , when a mistake in a confrontation with Two - Face caused a man to die and nearly killed Bruce . He also comes to appreciate the incredible physical and
mental burden Bruce places on himself in donning the Batsuit . During the story , a firm bond arises between Dick and Tim as they share Wayne Manor together in
Bruce 's and Alfred 's absence . It is revealed later in `` No Man 's Land '' that Bruce also used this time to set up contingency bases throughout Gotham . ``
Troika '' ( edit ) Batman 's costume 's debut during `` Troika . ''
</item 20>
=== END ITEM id=90d8a5aa4c0c8f76 ===

=== ITEM id=5888368f35012e9e ===
Gold sentences and facts:
Sentence 0: Lee Dong-hae (hangul: 이동해; hanja: 李東海; born October 15, 1986) is a South Korean singer, songwriter and actor.
  Fact 0.0: Lee Dong-hae was born on October 15, 1986.
  Fact 0.1: Lee Dong-hae's name in Hangul is 이동해.
  Fact 0.2: Lee Dong-hae's name in Hanja is 李東海.
  Fact 0.3: Lee Dong-hae is a South Korean singer.
  Fact 0.4: Lee Dong-hae is a South Korean songwriter.
  Fact 0.5: Lee Dong-hae is a South Korean actor.
Sentence 1: Costadinos Contostavlos (born 11 June 1987), better known by his stage name Dappy, is an English singer, songwriter, rapper, and actor.
  Fact 1.0: Costadinos Contostavlos was born on 11 June 1987.
  Fact 1.1: Costadinos Contostavlos is better known by his stage name Dappy.
  Fact 1.2: Costadinos Contostavlos is an English singer.
  Fact 1.3: Costadinos Contostavlos is an English songwriter.
  Fact 1.4: Costadinos Contostavlos is an English rapper.
  Fact 1.5: Costadinos Contostavlos is an English actor.

Retrieved items:
<item 1>
Lee–Lin rivalry
The Lee–Lin rivalry is between two legendary badminton players, Datuk Wira Lee Chong Wei of Malaysia and Lin Dan of China.

 The rivalry is considered to be one of, if not, the greatest rivalry in badminton history.

 More often than not, the dominance of the two legendary shuttlers have been compared to that of tennis greats Roger Federer and Rafael Nadal in tennis.

 They have played a total of 38 times, and Lin Dan leads their rivalry 26–12.

 Lee Chong Wei and Lin Dan are by far the two of the most dominant players across three generations and many regard Lin Dan and Lee Chong Wei as the 2 greatest
badminton players of all time.

 In their homeland, each hold a military rank, with Lee a Commander (Honorary) of the Royal Malaysian Navy Volunteer Reserve Unit and Lin a retired
Lieutenant-Colonel in the People's Liberation Army having being promoted from the ranks of Lieutenant-Commander and Major respectively, meaning they have the
same seniority in terms of military rank.
</item 1>

<item 2>
Lee Won-il
Lee Won-il (; born December 12, 1979) is a South Korean chef and television personality.

 He is currently a cast member in the variety show "Please Take Care of My Refrigerator".

 He is owner and chef of "Dear.

 bread".
</item 2>

<item 3>
Kim Dong-jun (footballer)
Kim Dong-jun (Korean: 김동준 , born 19 December 1994) is a South Korean footballer who plays as a goalkeeper for Yonsei University and South Korea national team.
</item 3>

<item 4>
Dave Hemingway
Dave Hemingway (born David Robert Hemingway, 20 September 1960) is an English musician and songwriter, and was a vocalist for the Hull-based band The Beautiful
South until they disbanded in 2007.

 Previously he had been a member of The Housemartins.
</item 4>

<item 5>
Dan Clark
Daniel Gregory Clark (born 3 July 1976 in Bromley, London) is an English actor, comedian, writer, director, and singer.

 He is best known for playing Don Danbury on the BBC Three sitcom "How Not to Live Your Life", which he also wrote, co-produced, and sometimes directed.

 He has been a regular on the British comedy scene as both a sketch and stand-up comedian.
</item 5>

<item 6>
Can We Talk
The song has also been covered by a Japanese/Korean singer during June 2008.

 The song became the opening theme to the 2012 sitcom "1600 Penn".

 The song was sampled in hip hop duo Luniz's song "Playa Hata" from their debut album "Operation Stackola".

 The song was sung by 19-year-old Victor Sulfa during the semi-finals on season 3 of "New Zealand Idol" as well as Nikko Smith during the Top 10 round on season
4 of "American Idol".

 The song has been featured on at least two different compilation albums including Disc 14 of "Classic Soul Ballads" entitled "Tender Love" and Volume 6 of
MTV's "Party to Go" compilation albums series entitled "MTV Party to Go 6".
</item 6>

<item 7>
Mark Lee Ping-bing
Mark Lee Ping-bing (李屏賓; born August 8, 1954) is a Taiwanese cinematographer, photographer and author with over 70 films and 21 international awards to his
credit including 2 Glory Of The Country Awards from the Government Information Office of Taiwan and the president of Taiwan's Light Of The Cinema Award.

 Lee began his film career in 1977 and in 1985 he started his prolific collaboration with Taiwanese filmmaker Hou Hsiao-hsien.

 Known best for his use of natural lighting utilizing real film and graceful camera movement, Lee received the Grand Technical Prize at the Cannes Film Festival
in 2000 for "In the Mood for Love".

 A member of the Academy of Motion Picture Arts and Sciences, Lee was honored with nominations by the American Society of Cinematographers for its 2014 First
Annual Spotlight Award for Best Cinematography for his work on the 2012 film "Renoir" and by the French Academy of Cinema Arts for a Cesar Award for Best
Cinematography in 2014 also for the film "Renoir".
</item 7>

<item 8>
Danny Shirley
Danny Shirley (born August 12, 1956) is an American country music singer.

 He is best known as the lead singer of the country rock band Confederate Railroad, a role he has held since its formation in 1987.
</item 8>

<item 9>
ELDee
Lanre Dabiri (born May 23, 1977), better known by his stage name Eldee, stylized as eLDee, is a former Nigerian-American rapper, singer, and record producer but
now an IT Consultant based in the United_States "Lanre" is a diminutive for the Yoruba name "Olanrewaju" (which translates to ""Wealth is moving forward"").

 eLDee has a masters degree in Architecture from the University of Lagos, Nigeria.

 He is an original member of the band Trybesmen, which was started in 1998 with rappers KB and Freestyle.

 He hails from Lagos Island in Lagos State of Nigeria.
</item 9>

<item 10>
List of songs written by Lee Donghae
Lee Dong-hae (hangul: 이동해; hanja: 李東海; born October 15, 1986) is a South Korean singer, songwriter and actor.

 He is a member of the boy band Super Junior, its subgroup Super Junior-M, and Donghae & Eunhyuk, as well as the dance-centered group SM The Performance.

 He is one of the first four Korean artists to appear on Chinese postage stamps.
</item 10>

<item 11>
Dann Hume
Dann Hume (born Daniel Benjamin Cobbe, 1 September 1987, Whangaparaoa, New Zealand) is a singer-songwriter and record producer.

 Hume is the youngest of three brothers (with Peter Hume and Jon Hume) who make up the alternative rock band, Evermore since 1999.
</item 11>

<item 12>
Lee Donghae
Lee Dong-hae (hangul: 이동해; hanja: 李東海; born October 15, 1986) is a South Korean singer, songwriter and actor.

 He is a member of the boy band Super Junior, its subgroup Super Junior-M, and Super Junior-D&E, as well as the dance-centered group SM The Performance.

 He is one of the first four Korean artists to appear on Chinese postage stamps.
</item 12>

<item 13>
Eunhyuk
Lee Hyuk-jae (born April 4, 1986), better known by his stage name Eunhyuk, is a South Korean singer-songwriter and actor.

 He is a member of the South Korean boy group Super Junior and their subgroups, Super Junior-T and Super Junior-H.

 In 2011, he joined Super Junior's Mandopop subgroup, Super Junior-M and the duo Donghae & Eunhyuk; active in China and Japan respectively.
</item 13>

<item 14>
Danja (record producer)
Floyd Nathaniel "Nate" Hills (born February 22, 1982), professionally known as Danja , is an American record producer and songwriter from Virginia Beach,
Virginia.

 He has produced songs for prominent artists such as Justin Bieber, Monica, Britney Spears, Usher, Keri Hilson, T.I., Nelly Furtado, Kevin Cossom, Ciara, Mariah
Carey, Timbaland, Madonna, J. Cole, Kanye West, Whitney Houston, Missy Elliott, M.I.A., Justin Timberlake, JoJo, Joe Jonas, Simple Plan, The Clutch, Pink,
T-Pain, Diddy, Meek Mill, Björk and Duran Duran.
</item 14>

<item 15>
As One (musical duo)
As One () is a South Korean R&B duo consisting of Korean-American singers Lee Min-young (known as Lee Min) and Chae Da-hee (known as Crystal).

 They are signed to record label Brand New Music.
</item 15>

<item 16>
Dappy
Costadinos Contostavlos (born 11 June 1987), better known by his stage name Dappy, is an English singer, songwriter, rapper, and actor.

 He is best known for being the lead singer of the Camden-based grime trio N-Dubz, with his cousin Tulisa, and Fazer.

 He was known for his slightly unusual dress sense and his love for what he describes as "eye-catching headwear".

 His trademark was wearing a selection of woolly chullos (sometimes referred to as "Dappy hats"), turning up one or both of the ear-flaps of the hat.
</item 16>

<item 17>
Ms Panda and Mr Hedgehog
Panda and Hedgehog () is a 2012 South Korean romantic comedy television series starring Lee Donghae of Super Junior and Yoon Seung-ah.

 Produced by Song Hae-sung's TV production venture Lion Fish, it aired on Channel A from August 18 to October 7, 2012 on Saturdays and Sundays at 21:55 for 16
episodes.
</item 17>

<item 18>
Luton Airport (song)
Let's put the record straight on "Luton Airport" it was born out of an advert for Campari featuring Loraine Chase and other 'Celebrity' Actors.

 It was written off the back of the advert cashing in on its success .

 It was produced by Dave Dee at WEA records.

 The lead singer was not Dina Payne but a top TV dancer named Bee Rowley who worked with many of the leading TV choreographers of the 80's including Geoff
Richer, Nigel Lithco and Arlene Phillips- Dina along with two other girls in the group supplied the backing vocals.

 Cats UK with Bee Rowley as lead singer made a follow up cover version of " Sixteen Looking for Love" which failed to reach the charts.

 The group was disbanded.

 Despite their appearances on "T.O.P and making revenue from sales none of the 'Group received a penny for their hard work and time fronting and performing the
record because as often the song writers (NOT Dave Dee - the producer) took their royalties but didn't the artists.
</item 18>

<item 19>
Kim Dong-jun
Kim Dong-jun (hangul: 김동준; hanja: 金桐俊; born February 11, 1992) is a South Korean singer and actor.

 He is a member of the South Korean boyband and its sub-group ZE:A Five and ZE:A J.
</item 19>

<item 20>
Lee Won-il (born 1979) is a South Korean chef and TV personality, owner-chef of Dear. Bread, and a cast member of *Please Take Care of My Refrigerator*. He also
appeared on its 2016 spin-off *Cook Representative*. The entries describe South Korean crime and thriller films from 2007–2017, including *The Deal*, *The Boys
Who Cried Wolf*, *Deep Trap*, *A Violent Prosecutor*, *Office*, and *Fatal
</item 20>
=== END ITEM id=5888368f35012e9e ===

=== ITEM id=edc89778abece161 ===
Gold sentences and facts:
Sentence 0:  Obertraun is a popular holiday destination offering activities such as skiing, snowboarding in the winter and mountain biking, swimming and kayaking in the summer.
  Fact 0.0: Obertraun is a popular holiday destination.
  Fact 0.1: Obertraun offers skiing and snowboarding in the winter.
  Fact 0.2: Obertraun offers mountain biking in the summer.
  Fact 0.3: Obertraun offers swimming and kayaking in the summer.
Sentence 1:  The name "Salzkammergut" literally means "Estate of the Salt Chamber" and derives from the Imperial Salt Chamber, the authority charged with running the precious salt mines of the Habsburg Monarchy.
  Fact 1.0: The name 'Salzkammergut' literally means 'Estate of the Salt Chamber'.
  Fact 1.1: The name 'Salzkammergut' derives from the Imperial Salt Chamber.
  Fact 1.2: The Imperial Salt Chamber was the authority charged with running the precious salt mines of the Habsburg Monarchy.

Retrieved items:
<item 1>
Alpine National Park
The Alpine National Park is a national park located in the Central Highlands and Alpine regions of Victoria, Australia.

 The 646000 ha national park is located northeast of Melbourne.

 It is the largest National Park in Victoria, and covers much of the higher areas of the Great Dividing Range in Victoria, including Victoria's highest point,
Mount Bogong at 1986 m and the associated subalpine woodland and grassland of the Bogong High Plains.

 The park's north-eastern boundary is along the border with New South Wales, where it abuts the Kosciuszko National Park.

 On 7 November 2008 the Alpine National Park was added to the Australian National Heritage List as one of eleven areas constituting the Australian Alps National
Parks and Reserves.
</item 1>

<item 2>
The Inheritors (1998 film)
The Inheritors (original German title "Die Siebtelbauern" – "The Seventh-Part Farmers") is a 1998 Austrian-German film directed by Stefan Ruzowitzky.

 It stars Simon Schwarz and Sophie Rois and has won numerous awards.

 The film was selected as the Austrian entry for the Best Foreign Language Film at the 71st Academy Awards, but was not accepted as a nominee.
</item 2>

<item 3>
Graph query row:
entity: Salzkammergut
connection_path: ['Salzkammergut', 'Obertraun']
connection_relationships: ['LOCATED_IN']
related_relationship: LOCATED_IN
related_entity: Obertraun
</item 3>

<item 4>
Appenzell Alps
The Appenzell Alps (German: "Appenzeller Alpen" ) are a mountain range in Switzerland on the northern edge of the Alps.

 They extend into the cantons of Appenzell Ausserrhoden, Appenzell Innerrhoden and St. Gallen and are bordered by the Glarus Alps to the west and the Rätikon to
the south-east.
</item 4>

<item 5>
Crystal Mountain (British Columbia)
Crystal Mountain Resort was a small day-use ski area near West Kelowna, British Columbia, Canada.

 It has two chairlifts and one surface lift: a GMD Mueller doublechair, a Leitner-Poma triplechair, and a Doppelmayr T-bar.

 The ski area has 30 designated groomed runs and the resort also has many different tree trails and some glades.

 Despite the smaller size of the resort, which is considerably smaller than neighbouring resorts such as Big White Ski Resort and Silver Star Mountain Resort,
the mountain is of good size and is a popular destination for both experienced and first-time skiers, snowboarders and snowshoers.

 Despite the lower elevation, the resort receives heavy snowfall each year with many powder days throughout the winter season.

 It was long known as Last Mountain Ski Resort but has since changed its name to Crystal Mountain Resort in 1992.

 Crystal Mountain Resort offers lessons for skiing and snowboarding as well as offering rentals for snowshoeing.

 It has not been in operation since 2014 due to a lift malfunction of the Blue doublechair.
</item 5>

<item 6>
Appenzeller Sennenhund
The Appenzeller Sennenhund is a medium-size breed of dog, one of the four regional breeds of Sennenhund-type dogs from the Swiss Alps.

 The name Sennenhund refers to people called "Senn", herders in the Appenzell region of Switzerland.
</item 6>

<item 7>
List of Austrian mountain climbers
This is a list of Austrian mountaineers.

 On 5 of the 14 Eight-thousanders Austrians have made the first ascent, more than any other nation can claim.

 Out of the total of 9 Austrian mountaineers who made first ascents of Eight-thousanders, 3 have been members of the Edelweiss Club Salzburg, an association of
mountaineers founded in Salzburg in 1881
</item 7>

<item 8>
Aspen/Snowmass
Aspen Snowmass is a winter resort complex located in Pitkin County in western Colorado in the United States.

 Owned and operated by the Aspen Skiing Company it comprises four skiing/snowboarding areas on four adjacent mountains in the vicinity of the towns of Aspen and
Snowmass Village.

 The four areas collectively form one of the most famous winter resorts in the world and are annually the destination for visitors from all over the world.
</item 8>

<item 9>
Karl Anselm, 4th Prince of Thurn and Taxis
Karl Anselm, 4th Prince of Thurn and Taxis, full German name: "Karl Anselm Fürst von Thurn und Taxis" (2 June 1733, Frankfurt am Main, Free Imperial City of
Frankfurt, Holy Roman Empire – 13 November 1805, Winzer bei Regensburg, Electorate of Bavaria, Holy Roman Empire) was the fourth Prince of Thurn and Taxis,
Postmaster General of the Imperial Reichspost, and Head of the Princely House of Thurn and Taxis from 17 March 1773 until his death on 13 November 1805.

 Karl Anselm served as "Prinzipalkommissar" at the Perpetual Imperial Diet in Regensburg for Joseph II, Holy Roman Emperor and Francis II, Holy Roman Emperor
from 1773 to 1797.
</item 9>

<item 10>
Vaillant Arena
Vaillant Arena (Eisstadion Davos) is an arena in Davos, Switzerland.

 It is primarily used for ice hockey and is the home arena of HC Davos.

 It holds 7,080 people, of which 3,280 are seated.

 Every year the Spengler Cup is played in this arena.
</item 10>

<item 11>
Obertraun
Obertraun, Upper Austria is a village in the Salzkammergut, a region in Austria.

 It is located near the Hallstätter See (Hallstatt Lake) and Hoher Dachstein.

 Obertraun is a popular holiday destination offering activities such as skiing, snowboarding in the winter and mountain biking, swimming and kayaking in the
summer.
</item 11>

<item 12>
Salzkammergut
The Salzkammergut is a resort area located in Austria.

 It stretches from the City of Salzburg eastwards along the Austrian Alpine Foreland and the Northern Limestone Alps to the peaks of the Dachstein Mountains,
spanning the federal states of Upper Austria, Salzburg, and Styria.

 The main river of the region is the Traun, a right tributary of the Danube.

 The name "Salzkammergut" literally means "Estate of the Salt Chamber" and derives from the Imperial Salt Chamber, the authority charged with running the
precious salt mines of the Habsburg Monarchy.

 It is a UNESCO World Heritage Site.
</item 12>

<item 13>
Burgtheater (film)
Burgtheater is a 1936 Austrian drama film directed by Willi Forst.

 Most of the film was shot in the Burgtheater in Vienna.
</item 13>

<item 14>
Appenzell Wars
The Appenzell Wars (German: "Appenzeller Kriege" ) were a series of conflicts that lasted from 1401 until 1429 in the Appenzell region of Switzerland.

 The wars were a successful uprising of cooperative groups, such as the farmers of Appenzell or the craftsmen of the city of St. Gallen, against the traditional
medieval power structure represented by the House of Habsburg and the Prince-Abbot of the Abbey of St. Gall.
</item 14>

<item 15>
Duchy of Bernstadt
The Duchy of Bernstadt (German: "Herzogtum Bernstadt" , Polish: "Księstwo bierutowskie" , ) was a Silesian duchy centred on the city of Bernstadt (present-day
Bierutów) in Lower Silesia (now in Poland) and formed by separation from the Duchy of Oels (Oleśnica).

 It was first ruled by the Silesian Piasts dynasty, until its extinction in 1492.

 In 1495 it and the Duchy of Oels passed to the Dukes of Münsterberg, who came from the House of Poděbrady.

 In 1647 the Duchy of Bernstadt passed by marriage to the Dukes of Württemberg.
</item 15>

<item 16>
Soviet Unterzoegersdorf
Soviet Unterzoegersdorf (German: "Sowjet-Unterzögersdorf" ) is a fictitious country created by the art/technology/theory group monochrom.

 It is the "last existing appanage republic of the USSR", located inside the Republic of Austria.

 Unterzögersdorf is partially based on an existing village well-known to Johannes Grenzfurthner, the creator of the concept.

 As a kid and teenager, Grenzfurthner spent a lot of time at his grandparents' farm in the small village of Unterzögersdorf (a cadastral municipality of
Stockerau).

 His grandparents' stories about the Naziism, WWII and the Soviet occupation in allied-occupied Austria (1945-1955) form the inspirational basis of the
long-term project "Soviet Unterzoegersdorf".
</item 16>

<item 17>
Appenzeller cheese
Appenzeller cheese is a hard cow's-milk cheese produced in the Appenzell region of northeast Switzerland.

 A herbal brine, sometimes incorporating wine or cider, is applied to the wheels of cheese while they cure, which flavors and preserves the cheese while
promoting the formation of a rind.
</item 17>

<item 18>
Upper Saxon German
Upper Saxon (German: "Obersächsisch" ) is an East Central German dialect spoken in much of the modern German State of Saxony and in the adjacent parts of
Saxony-Anhalt and Thuringia.

 Though colloquially called "Saxon" ("Sächsisch" ), it is not to be confused with the Low Saxon dialect group in Northern Germany.

 Upper Saxon is closely linked to the Thuringian dialect spoken in the adjacent areas to the west.
</item 18>

<item 19>
South Bergish
South Bergish (German: "Südbergische Dialekte ") or Upper Bergish (German: "Oberbergische Dialekte ") is a group of German dialects of the Bergisches Land
Region East of the Rhine and approximately south of the Wupper and north of the Sieg.

 These dialects are part of the Ripuarian group and thus are also called East Ripuarian.

 Ripuarian dialects are also spoken west of the Rhine up to the German border, and in some small areas next to the respective borders in Belgium and in the
Netherlands.

 Ripuarian Bergish dialects belong to the Middle German group, and thus are varieties of High German, where they belong to the northmost ones.

 In the North, they border to the East Bergish and the West Bergish aka Low Bergish language groups, which are part of the Low Franconian group like Dutch.
</item 19>

<item 20>
Hundsheimer Berg
Hundsheimer Berg is a hill located in the Hundsheimer Berge hill range in Lower Austria, Austria close to the border with Slovakia.

 Its peak is 481 m above sea level which makes it the highest hill in the Hundsheimer Berge.

 The north slopes of the Hundsheimer Berg are covered with forests while the southern slopes have a steppe vegetation.

 Since 1965, a nature reserve with the same name, "Hundsheimer Berg", is located on these southern slopes.
</item 20>
=== END ITEM id=edc89778abece161 ===

=== ITEM id=1297bb8e6be375e2 ===
Gold sentences and facts:
Sentence 0: Wangaratta Wahine is an album by Australian band The Captain Matchbox Whoopee Band, released in 1974 and was their second album.
  Fact 0.0: Wangaratta Wahine is an album by the Australian band The Captain Matchbox Whoopee Band.
  Fact 0.1: Wangaratta Wahine was released in 1974.
  Fact 0.2: Wangaratta Wahine was the second album of The Captain Matchbox Whoopee Band.
Sentence 1:  He was declared an Australian Living Treasure by the National Trust of Australia in 1999.
  Fact 1.0: The subject of this sentence was declared an Australian Living Treasure by the National Trust of Australia.
  Fact 1.1: The subject of this sentence received this declaration in 1999.

Retrieved items:
<item 1>
Waltzing Matilda
"Waltzing Matilda" is Australia's best-known bush ballad, and has been described as the country's "unofficial national anthem".
</item 1>

<item 2>
Winwood (album)
Winwood is the first compilation album of music featuring Steve Winwood.

 This two-record set was issued in 1971 by United Artists Records and features music which Winwood performed with The Spencer Davis Group, Powerhouse, Traffic
and Blind Faith.

 UA Records issued this album after Winwood's band Traffic left UA when their home label Island Records set up their own American operation.

 Issued without Winwood's authorization as catalogue number UAS-9950, it was taken off the market after legal action by Winwood and Island Records.

 It was then reissued with minor changes as catalogue number UAS-9964.

 Currently out of print, it was issued on CD by Universal Music of Japan for the Japanese market.
</item 2>

<item 3>
He Will Have His Way
He Will Have His Way is a compilation album featuring male Australian and New Zealand musicians performing songs written by Neil Finn and Tim Finn (The Finn
Brothers), who are best known as members of Split Enz and Crowded House.

 It was released on 12 November 2010 and is a sequel to "She Will Have Her Way", a 2005 album featuring female Australian and New Zealand musicians.

 The two albums were later released together with extra tracks as the double CD "They Will Have Their Way".
</item 3>

<item 4>
Refugees of the Heart
Refugees of the Heart is the sixth solo studio album by Steve Winwood, released in 1990.

 The album contained the hit single, "One and Only Man", which topped the Mainstream Rock Tracks chart and saw the return of former Traffic bandmate Jim Capaldi
to Winwood's songwriting team.

 By coincidence, a Traffic reunion followed in 1994.

 Because of that collaboration, Winwood would not record another solo album until late 1997.

 Also "I Will Be Here" and "Another Deal Goes Down" were released as singles.

 Winwood stated about the closing track, “In The Light Of Day”: 'When Will and I wrote the song (.

.)

 it was our idea of what Nelson Mandela's dream was, while he was in prison.

 It was really just a fantasy of ours, but that’s what we based the song on.'
</item 4>

<item 5>
Doug Grean
Doug Grean is an American record producer, audio engineer, guitarist, based in Los Angeles.

 He has worked with artists Sheryl Crow, Ricki Lee Jones, Glen Campbell, Scott Weiland, Slash, Velvet Revolver, Stone Temple Pilots, The Crystal Method, Tim
McGraw, Cyndi Lauper, Annabella Lwin (Bow Wow Wow), Corey Glover (Living Color), Camp Freddy, DJ Hurricane and John Taylor (Duran Duran).

 Grean was formerly the lead guitarist and touring musical director for Scott Weiland and the Wildabouts.

 Some of Grean's television appearances with Weiland include: VH1 Legends, Last Call with Carson Daly, The Tonight Show with Jay Leno, and the Grammy awards
with Velvet Revolver as keyboardist, performing "All Across the Universe" with Stevie Wonder, Norah Jones, Bono, Steven Tyler, Brian Wilson, and Alison Krauss.
</item 5>

<item 6>
Beasts of Bourbon
Beasts of Bourbon are an Australian alternative rock, blues rock band formed in August 1983, with James Baker on drums (ex-Hoodoo Gurus), Spencer P. Jones on
guitar (The Johnnys), Tex Perkins on vocals (Dum Dums), Kim Salmon on guitar and Boris Sujdovic on bass guitar (both ex-The Scientists).

 Except for mainstays, Jones and Perkins, the line-up has changed as the group splintered and reformed several times.

 Their debut album, "The Axeman's Jazz" (July 1984), was the best selling Australian alternative rock album for 1984.

 Their debut single, "Psycho", is a cover version of the Leon Payne original, and was the best selling Australian alternative rock single for that year.

 However the group disbanded by mid-1985 and each member pursued other musical projects.

 They reformed in 1987 and issued a second album, "Sour Mash", in December 1988 on Red Eye Records.

 According to rock music historian, Ian McFarlane, it "virtually redefined the parameters of guitar-based rock'n'roll.
</item 6>

<item 7>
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
</item 7>

<item 8>
Live at Winterland 1978 (Avengers album)
Live at Winterland 1978 is a live album by the Avengers.

 It was released through online music stores on February 16, 2010.

 The album features a recording of their set on January 14, 1978 at the Winterland Ballroom in San Francisco, CA, when they opened for the Sex Pistols on what
would become the Sex Pistols final show, before reuniting years later.

 The Sex Pistols' set has been released on an album of the same name.

 Songs from this album were previously released on a couple 7" bootlegs titled "Penelope" and "Summer of Hate".
</item 8>

<item 9>
Australia (Gyroscope song)
"Australia" is a song by Australian rock band Gyroscope, from the album "Breed Obsession".

 It was released as the third single from their highly successful album, which peaked at number one on the Australian Albums Chart.

 The song was released to radio in May 2008, and was released as a CD single and digital download on 14 June 2008, along with two acoustic pieces.

 One of those being a live acoustic version of "Australia", the other a live acoustic cover of Chris Isaak's "Wicked Game".
</item 9>

<item 10>
Michael Leunig
Michael Leunig (born 2 June 1945), typically referred to as Leunig (his signature on his cartoons), is an Australian cartoonist, poet and cultural commentator.

 His best known works include "The Adventures of Vasco Pyjama" and the "Curly Flats" series.

 He was declared an Australian Living Treasure by the National Trust of Australia in 1999.
</item 10>

<item 11>
Praises to the War Machine
Praises to the War Machine is the debut and only solo release/album by heavy metal vocalist Warrel Dane from Nevermore, released on April 25, 2008.

 The album was produced by Peter Wichers, who was tapped by Dane to work on the album while Wichers was still a member of Soilwork.

 After leaving that band in 2007, Wichers co-wrote the album with Dane and played on eight of its tracks.

 Soilwork drummer Dirk Verbeuren and former Himsa guitarist Matt Wicklund also played on the album.

 Nevermore guitarist Jeff Loomis and the band's touring guitarist at the time Chris Broderick make guest appearances, along with James Murphy, who had performed
on the Nevermore album "This Godless Endeavor".

 "Praises to the War Machine" includes two cover songs, The Sisters of Mercy's "Lucretia My Reflection" and "Patterns" by Paul Simon.

 Dane had previously covered a Simon song on Nevermore's album "Dead Heart in a Dead World".
</item 11>

<item 12>
Wangaratta Wahine
Wangaratta Wahine is an album by Australian band The Captain Matchbox Whoopee Band, released in 1974 and was their second album.

 It was recorded at top recording studio Armstrong Studios in Melbourne and the cover art was by famed Australian artist Michael Leunig.
</item 12>

<item 13>
Light Surrounding You
"Light Surrounding You" is the second single by alternative rock band, Evermore, taken from their second studio album, "Real Life" (June 2006).

 It was written by Dann Hume, the group's drummer and lead singer and guitarists Jon Hume.

 The record is co-produced by Jon Hume.

 The song was released in October 2006 and peaked at No. 15 on the RIANZ Singles Chart in New Zealand and number one on the ARIA Singles Chart, making it
Evermore's most successful single in Australia.

 It was the first single by a New Zealand artist to top the Australian charts since "How Bizarre" by OMC in 1996.
</item 13>

<item 14>
The Preytells
The Preytells were an Australian indie rock band from Perth, formed in 2004 by Jessica Bennett (a.k.a. Audrey Tell) on lead guitar and backing vocals, Simon
Okely (a.k.a. Will Tell) on guitar and lead vocals, Jaclyn Pearson on drums and percussion and Cameron Stewart on bass guitar and backing vocals.

 Their sole album, "Flood Songs/June Songs", was issued in September 2009; before they disbanded later that year.

 Their single, "Shout!"

 ( May 2008), was nominated for WAM Song of the Year in the Pop category in 2008; while, "Lord Hold My Hand", was nominated for the same category in 2009.
</item 14>

<item 15>
Bruce Rowland
Bruce Rowland (born May 9, 1942 in Melbourne) is a well-known Australian composer.

 He composed the soundtrack for the 1982 movie "The Man from Snowy River", as well as the soundtrack for its 1988 sequel "The Man from Snowy River II" (which
has the United States title of "Return to Snowy River", and the United Kingdom title of "The Untamed").

 Both films were based on Banjo Paterson's poem The Man from Snowy River.

 His other film scores include "Now and Forever" (1983), "Phar Lap" (1983), "Bushfire Moon" (1987), "Cheetah" (1989), "Weekend with Kate" (1990), "Gross
Misconduct" (1993), "Andre" (1994), "Lightning Jack" (1994), "Zeus and Roxanne" (1997) and the TV movie "" (1997).
</item 15>

<item 16>
Leah Flanagan
Leah Flanagan is a singer-songwriter from Sydney, NSW.

 Leah has appeared on Australian TV shows Spicks & Specks and RockQuiz, has released 2 albums and toured extensively through Australia with her music and part
of festival ensembles.

 Leah’s status as an Indigenous musician is one of pride and respect; she has helped make history with such recent essential albums as Archie Roach’s 25th
anniversary reissue of Charcoal Lane and Buried Country 1.5, The Story of Aboriginal Country Music.

 Her latest album Saudades was recorded at the studio of Midnight Oil's Jim Moginie and mixed by Paul McKercher (You Am I, Augie March)
</item 16>

<item 17>
RPA &amp; The United Nations of Sound
The band played in Australia also during the Splendour in the Grass Festival in late July.

 The band's debut album as Richard's backing lineup, entitled "United Nations of Sound", was released on 19 July 2010.

 "Born Again", the first proper single, was officially released the same day of the album as a digital download.
</item 17>

<item 18>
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
</item 18>

<item 19>
Inamorata (album)
Inamorata is the 18th album by the country rock band Poco.

 Featuring guest spots by former members Timothy B. Schmitt, Richie Furay and George Grantham (the only member missing from the classic years line up was Jim
Messina), this would be the last album that the band would record for Atlantic Records.

 After this the original line up (Richie Furay, Rusty Young, Jim Messina, Randy Meisner and George Grantham) would reform for the 1989 release "Legacy".
</item 19>

<item 20>
Daddy's Hands (band)
Daddy's Hands was a Canadian experimental rock band formed in Victoria, British Columbia, Canada, by singer/guitarist Dave Wenger, bassist Emily Bauslaugh,
drummer Jonah Fortune, and saxophonist Jonathan Pollard.

 Dave Wenger and Emily Bauslaugh had been involved in the British Columbian hardcore/emo scene before forming the band, being in bands M Blanket and Ache Hour
Credo, and the band Floragore respectively.

 Daddy's Hands has released two demo tapes, one EP and two full-length albums.

 The band gigged extensively in the 90s, even playing a radio show with Nardwuar.

 Despite achieving little commercial success, the band has been referred to as highly influential in the West Coast music scene.

 Lead singer Wenger, highly regarded by some critics, has been referred to as Montreal's Peter Laughner.
</item 20>
=== END ITEM id=1297bb8e6be375e2 ===
