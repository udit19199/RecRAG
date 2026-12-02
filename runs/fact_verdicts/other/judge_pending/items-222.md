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

=== ITEM id=336d269ebb742810 ===
Gold sentences and facts:
Sentence 0: Lynne is the eldest of the Slater sisters and she arrives in Albert Square in 2000 with her family : father Charlie ( Derek Martin ) ; sisters Kat ( Jessie Wallace ) , Little Mo ( Kacey Ainsworth ) and Zoe ( Michelle Ryan ) , and grandmother Mo ( Laila Morse ) . Unlike Little Mo and Zoe , Lynne is aware that Zoe is in fact Kat 's daughter and helps keep the family secret until Kat reveals the truth to Zoe .
  Fact 0.0: Lynne is the eldest of the Slater sisters.
  Fact 0.1: Lynne arrives in Albert Square in 2000.
  Fact 0.2: Lynne arrives in Albert Square with her family.
  Fact 0.3: Lynne's father is Charlie, played by Derek Martin.
  Fact 0.4: Lynne's sister Kat is played by Jessie Wallace.
  Fact 0.5: Lynne's sister Little Mo is played by Kacey Ainsworth.
  Fact 0.6: Lynne's sister Zoe is played by Michelle Ryan.
  Fact 0.7: Lynne's grandmother is Mo, played by Laila Morse.
  Fact 0.8: Unlike Little Mo and Zoe, Lynne is aware that Zoe is in fact Kat's daughter.
  Fact 0.9: Lynne helps keep the family secret that Zoe is Kat's daughter until Kat reveals the truth to Zoe.

Retrieved items:
<item 1>
Dancing on Ice
A Danniella Westbrook N / A Charlene Tilton N / A Mark Hanretty N / A Nadia Sawalha Rosemary Conley Oona King Injured Donna Air Jodeyne Higgins N / A Johnson
Beharry Chico N / A Florentine Houdinière N / A Donal MacIntyre N / A Marika Humphreys Sean Wilson N / A Ale Izquierdo N / A Max Evans Robin Johnstone N / A
Gareth Thomas Joe Pasquale N / A Melanie Lambert N / A Kyran Bracken Michael Underwood Michael Underwood Mikey Graham N / A Melody Le Moal N / A Lemar Kristina
Lenko Stefan Booth Stephen Gately Greg Rusedski Graeme Le Saux N / A Andrei Lipanov N / A Clare Buckfield Natalie Pinkham Gemma Bissix Sinitta N / A Heidi Range
N / A Bonnie Langford N / A Susie Lipanova N / A Steve Backley Todd Carty Jeremy Sheffield N / A Sylvain Longchambon N / A Jennifer Metcalfe Injured Samia
Ghadie Jorgie Porter Stephanie Waring Brandee Malto N / A Antony Cotton Sergey Malyshev
</item 1>

<item 2>
Slasher (TV series)
Mark Ghanimé as Justin Faysal , who with husband Robin purchased several properties in Waterbury , including the storefront location that serves as Sarah 's art
gallery . Dylan Taylor as Bryan Ingram , Sarah 's father Alysa King as Rachel Ingram , Sarah 's mother Victoria Snow as Sonja Edwards , Brenda 's former
childhood friend and her intended victim in a prom night 1968 incident . Hannah Endicott - Douglas as Ariel Peterson , Heather 's missing daughter Shawn Ahmed
as Sharma , an officer in Waterbury 's police force Booth Savage as Ronald Edwards , the Mayor of Waterbury Susannah Hoffman as Marjorie Travers , a prostitute
and drug addict Season 2 : Guilty Party ( edit ) Leslie Hope as Judith Berry Lovell Adams - Gray as Peter Broome Jim Watson as Noah Jenkins Christopher Jacot as
Antoine Paulino Nunes as Mark Rankin Ty Olsson as Glenn Morgan / Benny Ironside : A former prisoner , and the sixth to die in the present . A year ago , Benny
was serving time in prison when he met a new inmate with whom he entered into a romantic relationship .
</item 2>

<item 3>
Dancing on Ice
( hide ) Professional Series 1 Series 2 Series 3 Series 4 Series 5 Series 6 Series 7 Series 8 Series 9 Series 10 Pavel Aubrecht N / A Ulrika Jonsson Samantha
Mumba Jessica Taylor Sharron Davies N / A Vanessa Bauer N / A Jake Quickenden Victoria Borzenkova N / A Tim Vincent N / A Andrew Buchanan N / A Anthea Turner
Zaraah Abrahams N / A Brooke Castile N / A Corey Feldman N / A Brianne Delcourt N / A Kieron Richardson Sam Attwater Sébastien Foucan Matt Lapinskas Gareth
Gates Alex Beresford Matt Evers Bonnie Langford Lisa Scott - Lee Suzanne Shaw Zoë Salmon Heather Mills Denise Welch Jorgie Porter Pamela Anderson Suzanne Shaw
Candice Brown Maria Filippov N / A Duncan James Gareth Gates Ray Quinn Gary Lucy Craig McLachlan Andy Akinwolere Shayne Ward Ray Quinn N / A Hamish Gaman N / A
Perri Shakes - Drayton Isabelle Gauthier N / A Jeff Brazier N / A Matthew Gonzalez N / A Danniella Westbrook N / A Charlene Tilton N / A Mark Hanretty N /
</item 3>

<item 4>
Sheila Carter
Forrester Steffy Forrester Thomas Forrester Quinn Fuller Brooke Logan Hope Logan Katie Logan Coco Spectra Sally Spectra Shirley Spectra Bill Spencer Caroline
Spencer Liam Spencer Wyatt Spencer Recurring characters Alison Montgomery Justin Barber Bradley Baker Julius Avant Vivienne Avant Saul Feinberg Antonio
Dominguez Thorne Forrester Felicia Forrester Kristen Forrester Bridget Forrester C.J. Garrison Deacon Sharpe Taylor Hayes Donna Logan Sasha Thompson Carter
Walton James Warwick Charlie Webber John Forrester Jarrett Maxwell Mateo Darlita Notable previous characters Ashley Abbott Adam Alexander Macy Alexander Morgan
DeWitt Deveney Dixon Dante Damiano Kimberly Fairchild Lauren Fenmore Aly Forrester Caroline Spencer Darla Einstein Margo Lynley Dayzee Leigh Marcus Forrester
Maggie Forrester Jessica Forrester Phoebe Forrester Stephanie Forrester Clarke Garrison Agnes Jones Whipple Jones Oliver Jones Owen Knight Beth Logan Stephen
Logan Storm Logan Erica Lovejoy Jake Maclaine Mark Maclaine Massimo Marone Jackie Marone Nick Marone Oscar Marone Amber Moore Sally Spectra Bill Spencer Karen
Spencer Danielle Spencer Production crew Executive Producer Bradley Bell Head Writers Bradley Bell Michael Minnis Creators William J.
</item 4>

<item 5>
List of The Fall characters
After leaving Paul for a short time , believing he slept with Katie , the two reconcile and she flees Ireland with him . In series 2 , they return . Sally Ann
is pregnant with her third child , though she suffers a miscarriage . Following her arrest for assisting an offender , Sally attempts to kill her children . Pc
Danielle Ferrington ( edit ) PC Danielle Ferrington ( Niamh McGrady ) , a Police Constable first seen attending a breaking and entering call at Sarah Kay 's
home . She blames herself for Kay 's murder and tells Gibson this , resulting in her being recruited by Stella to work with Operation Musicman . Dani is a
skilled investigator , and proves herself invaluable to the team . She speaks openly of her homosexuality to bisexual Gibson , and as a result the two develop
both a professional and a personal bond . She later returns to patrol , believing she can do the most good on the street . It is in this capacity that she is
involved in a gunfight with Spector and , following her suspension from front - line duty , is re-recruited by Stella . Det . Ch . Insp .
</item 5>

<item 6>
Lynne Hobbs
Unsourced material may be challenged and removed . ( March 2011 ) ( Learn how and when to remove this template message ) Lynne Hobbs EastEnders character
Portrayed by Elaine Lordan Duration 2000 -- 2004 First appearance Episode 2003 18 September 2000 ( 2000 - 09 - 18 ) Last appearance Episode 2756 2 July 2004 (
2004 - 07 - 02 ) Created by Tony Jordan Introduced by John Yorke Spin - off appearances Slaters in Detention ( 2003 ) Classification Former ; regular Profile
Other names Lynne Slater Occupation Café worker ( show ) Family Father Charlie Slater Mother Viv Slater Sisters Kat Slater Little Mo Mitchell Belinda Peacock
Husband Garry Hobbs ( 2001 -- 2004 ) Daughters Vivienne Hobbs Grandmothers Mo Harris Uncles Harry Slater Nephews Freddie Mitchell Nieces Zoe Slater Lynne Hobbs
( also Slater ) is a fictional character from the BBC soap opera EastEnders , played by Elaine Lordan from September 2000 to July 2004 .
</item 6>

<item 7>
Slasher (TV series)
Cast and characters ( edit ) Recurring cast members ( edit ) Actor Character per season The Executioner Guilty Party Katie McGrath Sarah Bennett Does not appear
Brandon Jay McLaren Dylan Bennett Does not appear Steve Byers Cam Henry Does not appear Patrick Garrow Tom Winston Does not appear Dean McDermott Iain Vaughn
Alan Haight Christopher Jacot Robin Turner Antoine Wendy Crewson Brenda Merrit Does not appear Leslie Hope Does not appear Judith Berry Lovell Adams - Gray Does
not appear Peter Broome Paula Brancati Jana Singer Dawn Duguin Jim Watson Young Alan Henry Noah Jenkins Paulino Nunes Does not appear Mark Rankin Ty Olsson Does
not appear Benny Ironside Joanne Vannicola Debbie Renée Sebastian Pigott Does not appear Owen `` Wren '' Turnbull Madison Cheeatow Does not appear Keira Melinda
Shankar Does not appear Talvinder Gill Kaitlyn Leeb Does not appear Susan Lam Rebecca Liddiard Does not appear Andi Criss Jefferson Brown Trent McBride Gene
Season 1 : the Executioner ( edit ) Main ( edit ) Katie McGrath as Sarah Bennett . An artist , Sarah returns with her husband to Waterbury , where she becomes
proprietor of her own art gallery .
</item 7>

<item 8>
Lynne Hobbs
In January 2016 , Lynne attends Charlie 's funeral off - screen . Creation and development ( edit ) In 2000 , EastEnders ' executive producer John Yorke decided
to introduce the `` classic '' Slater family . He felt the show needed to go back to its roots and bring back some traditional values . BBC 's head of drama ,
Mal Young commented , `` We do not have enough solid families in the soap , there were a lot of fractured families and people who were alone . '' The family
were created as a replacement for the di Marco family , who were axed by Yorke . The family consisted of , grandmother Mo Harris ( Laila Morse ) , father
Charlie ( Derek Martin ) , his four children , Lynne ( Elaine Lordan ) , Kat ( Jessie Wallace ) , Little Mo ( Kacey Ainsworth ) , Zoe ( Michelle Ryan ) , as
well as Lynne 's boyfriend Garry Hobbs ( Ricky Groves ) . It later transpired that Kat was the mother of Zoe , after being raped by her uncle Harry Slater (
Michael Elphick ) .
</item 8>

<item 9>
Lynne Hobbs
2000 -- 2004 ( edit ) Lynne is in a relationship with hapless mechanic Garry Hobbs ( Ricky Groves ) and spends much of her time despairing over Garry 's
inability to fully commit to their relationship . All Lynne really wants is to marry Garry , settle down and raise a family but while Garry loves Lynne , he is
reluctant to lose his `` bachelor status '' and he spends much of his time dodging Lynne 's ' hints ' about marriage . However , Lynne ( and the rest of the
Slaters ) wear Garry down and the two eventually get engaged . Lynne works in Ian Beale 's ( Adam Woodyatt ) café and often clashes with co-worker , Janine
Butcher ( Charlie Brooks ) , who regularly slacks off work and flirts with Garry to irritate her . This culminates in Lynne eventually getting Janine fired and
the two become enemies thereafter . In 2001 , Lynne becomes friends with womanising club owner Beppe di Marco ( Michael Greco ) and she often babysits his son ,
Joe ( Jake Kyprianou ) .
</item 9>

<item 10>
Lynne Hobbs
Lynne is a fierce judge of right and wrong , although she is not always able to practise what she preaches . She has a turbulent relationship with husband Garry
( Ricky Groves ) , but despite her complaints about him , it ends up being Lynne 's adultery that puts their relationship in jeopardy long before Garry strays .
Contents ( hide ) 1 Storylines 1.1 Backstory 1.2 2000 -- 2004 2 Creation and development 3 In popular culture 4 References 5 External links Storylines ( edit )
Backstory ( edit ) Lynne is the eldest of the Slater sisters and she arrives in Albert Square in 2000 with her family : father Charlie ( Derek Martin ) ;
sisters Kat ( Jessie Wallace ) , Little Mo ( Kacey Ainsworth ) and Zoe ( Michelle Ryan ) , and grandmother Mo ( Laila Morse ) . Unlike Little Mo and Zoe , Lynne
is aware that Zoe is in fact Kat 's daughter and helps keep the family secret until Kat reveals the truth to Zoe .
</item 10>

<item 11>
List of The Fall characters
Katie is a gifted musician and uses online videos to express her feelings . During series 2 she becomes deeply embroiled in Paul 's life . Paul ties her up in a
hotel room , for example , whilst Katie breaks into a house wearing a shirt with Spector 's face on . Benedetto is placed under police surveillance and later
arrested whilst trying to dispose of evidence that implicates Paul in the murders . In series three , she attacks a girl with acid , and is detained for her
crimes . During this time , she reveals to Stella that her father 's death had a severe emotional impact on her , and she has been self - harming . Sally Ann
Spector ( edit ) Sally Ann Spector ( Bronagh Waugh ) , the wife of Paul Spector and a neonatal nurse . She has a deep devotion to Paul , but is wary of his
character as she has never met his family . Sally Ann is the mother of his two children and is unaware of his dark side . Over the course of the series , she
becomes embroiled in his crimes without her knowledge , and even provides a false alibi to the police .
</item 11>

<item 12>
Dancing on Ice
Daniel Whiston Robin Cousins Karen Barber Nicky Slater Jason Gardiner Emma Bunton Michael Ball ( week 6 ) Angela Rippon ( week 7 ) 6 9 January 2011 27 March
2011 16 Sam Attwater Brianne Delcourt Robin Cousins Jason Gardiner Emma Bunton N / A 7 8 January 2012 25 March 2012 15 Matthew Wolfenden Nina Ulanova Phillip
Schofield Christine Bleakley Robin Cousins Louie Spence Katarina Witt 8 6 January 2013 10 March 2013 12 10 Beth Tweddle Daniel Whiston Robin Cousins Karen
Barber Jason Gardiner Ashley Roberts 9 5 January 2014 9 March 2014 14 Ray Quinn Maria Filippov Nicky Slater ( weeks 6 & 7 ) 10 7 January 2018 11 March 2018 12
Jake Quickenden Vanessa Bauer Phillip Schofield Holly Willoughby Jordan Banjo ( Backstage ) Christopher Dean Jayne Torvill Jason Gardiner Ashley Banjo N / A
Presenters , judges and coaches Presenters gallery Phillip Schofield ( 2006 -- 2014 ,
</item 12>

<item 13>
Krysten Ritter
The The Last International Playboy Ozzy 2008 27 Dresses Gina the goth 2008 What Happens in Vegas Kelly 2009 Glock Beretta Short film 2009 Confessions of a
Shopaholic Suze Cleath - Stuart She 's Out of My League Patty How to Make Love to a Woman Lauren 2011 Killing Bono Gloria 2011 Life Happens Kim Also writer and
co-producer 2011 Margaret Shopgirl 2012 BuzzKill Nicole 2012 Vamps Stacy Daimen 2012 Refuge Amy 2014 Listen Up Philip Melanie 2014 Veronica Mars Gia Goodman
2014 Asthma Ruby 2014 Search Party Christy 2014 Big Eyes DeAnn 2017 Hero , The The Hero Lucy Television ( edit ) Year Title Role Notes Whoopi Brynn Episode : ``
The Squatters '' One Life to Live Kay 4 episodes Law & Order Tracy Warren Episode : `` Everybody Loves Raimondo 's '' Tanner on Tanner Saleswoman 2 episodes
2005 Jonny Zero Quinn Episode : `` Pilot '' 2005 -- 2006 Veronica Mars Gia Goodman Recurring role ; 8 episodes 2006 Bedford Diaries ,
</item 13>

<item 14>
Dancing on Ice
Cousins was absent for weeks 6 and 7 due to commentating the 2014 Winter Olympics , so former judge Nicky Slater returned in his place and Barber was temporary
head judge . Celebrity Original series Professional partner Status Jorgie Porter Series 7 -- 2nd Sylvain Longchambon Eliminated 1st Joe Pasquale Series 8 -- 7th
Robin Johnstone Eliminated 2nd David Seaman Series 1 -- 4th Frankie Poultney Eliminated 3rd Gary Lucy Series 5 -- 2nd Katie Stainsby Eliminated 4th Todd Carty
Series 4 -- 9th Alexandra Schauman Eliminated 5th Zaraah Abrahams Series 3 -- 3rd Andrew Buchanan Eliminated 6th Bonnie Langford Series 1 -- 3rd Andrei Lipanov
Eliminated 7th Gareth Gates Series 3 -- 4th Brianne Delcourt Eliminated 8th Suzanne Shaw Series 3 -- 1st Matt Evers Eliminated 9th Kyran Bracken Series 2 -- 1st
Nina Ulanova Eliminated 10th Sam Attwater Series 6 -- 1st
</item 14>

<item 15>
Lynne Hobbs
links ( edit ) Lynne Hobbs at BBC Online EastEnders characters Present and future characters Kathy Beale Sharon Watts Ian Beale Dot Cotton Martin Fowler Phil
Mitchell Sonia Fowler Robbie Jackson Mel Owen Billy Mitchell Mo Harris Kat Slater Patrick Trueman Louise Mitchell Bobby Beale Stacey Slater Jean Slater Honey
Mitchell Denise Fox Max Branning Janet Mitchell Shirley Carter Jay Brown Rainie Cross Masood Ahmed Jack Branning Whitney Dean Tiffany Butcher Kim Fox Cora Cross
Tina Carter Linda Carter Mick Carter Charlie Cotton ( hide ) Past characters AJ Ahmed Della Alexander Johnny Allen Ruby Allen Aunt Sal Tom Banks Geoff Barnes
Clare Bates Debbie Bates Laurie Bates Nigel Bates Cindy Beale Jane Beale Laura Beale Lou Beale Lucy Beale Pete Beale Peter Beale Steven Beale Polly Becker Adam
Best Manda Best Abi Branning Alice Branning April Branning Bradley Branning Derek Branning Jim Branning Lauren Branning Suzy Branning Tanya Branning Aidan
Brosnan Diane Butcher Frank Butcher Janine Butcher Liam Butcher Mo Butcher Pat Butcher Ricky Butcher Kelvin Carpenter Tony Carpenter Nancy Carter Stan Carter
Zsa Zsa Carter Lorna Cartwright Barry Clark Christian Clarke Paul Coker Richard Cole Julie Cooper Ashley Cotton Charlie Cotton ( 1986
</item 15>

<item 16>
Dancing on Ice
Karen Kresge did not return as a judge for a second series and was replaced by five - time European champion Natalia Bestemianova . The contestants for the
second series were : Celebrity Known for Professional partner Status Neil Fox TV & radio presenter Pam O'Connor Eliminated 1st Phil Gayle Journalist & TV
presenter Natalia Pestova Eliminated 2nd Ulrika Jonsson TV presenter Pavel Aubrecht Eliminated 3rd Stephen Gately Singer ( Boyzone ) Kristina Lenko Eliminated
4th Kay Burley TV presenter Fred Palascak Eliminated 5th Lisa Scott - Lee Singer ( Steps ) Matt Evers Eliminated 6th Lee Sharpe Footballer Frankie Poultney
Eliminated 7th Emily Symons Actress Daniel Whiston Eliminated 8th Duncan James Singer ( Blue ) Maria Filippov Third place Clare Buckfield Actress Andrei Lipanov
Second place Kyran Bracken Rugby player Melanie Lambert Winner Series 3 ( 2008 ) Main article : Dancing on Ice ( series 3 ) The commissioning of the third
series of Dancing on Ice was first confirmed by Phillip Schofield at the BAFTA awards .
</item 16>

<item 17>
Dancing on Ice
Jorgie Porter Stephanie Waring Brandee Malto N / A Antony Cotton Sergey Malyshev Tamara Beckwith N / A Aggie MacKenzie N / A Molly Moenkhoff N / A Bobby Davro N
/ A Alex Murphy N / A Kem Cetinay Darya Nucci N / A Jeremy Edwards N / A Pam O'Connor David Seaman Neil Fox N / A Vicky Ogden N / A Andy Whyment Joe Pasquale
Sam Attwater N / A Fred Palascak N / A Kay Burley Sarah Greene Melinda Messenger Emily Atack N / A Zaraah Abrahams Natalia Pestova N / A Phil Gayle N / A
Frankie Poultney N / A Lee Sharpe Chris Fountain Ellery Hanley Danny Young Comedy Dave Mark Rhodes N / A David Seaman N / A Colin Ratushniak N / A Laura
Hamilton N / A Sean Rice N / A Angela Rippon Chemmy Alcott N / A Łukasz Różycki N / A Elen Rivas Laila Morse N / A Beth Tweddle N / A Todd Sand Kelly Holmes N /
A Alexandra Schauman N / A Dr.
</item 17>

<item 18>
Slasher (TV series)
When Keira wakes up she sees Peter hanging . She also finds a letter Peter wrote to Talvinder 's parents , confessing to the crime , trying to give them closure
. Admitting that Owen was innocent , they laid the crime on him . Skip ahead a bit : Keira is safe , back home . She meets with Dawn , who 's preparing to turn
herself in to the police , to atone for her terrible sins . From a distance , Judith watches them , still followed by the haunting ghost of her son . Neither of
them have forgotten Dawn , they 'll wait until she 's free . Development and production ( edit ) Aaron Martin was inspired to write Slasher after his work on
the first season of the medical series Saving Hope , including his writing of two Hope episodes where , in his words , `` people got chopped up . '' Martin
would write the first episode of Slasher as a spec script , with two intentions for doing so : To offer it to prospective studios , and to show a writing style
that was different from his previous work ( e.g. Saving Hope , Degrassi : The Next Generation , Being Erica ) .
</item 18>

<item 19>
Sheila Carter
and Colleen Daniel and Lily Devon and Hilary `` Nadia 's Theme '' ( hide ) The Young and the Restless characters Present and future characters Ashley Abbott
Billy Abbott Jack Abbott Jill Abbott John Abbott Johnny Abbott Traci Abbott Cane Ashby Charlie Ashby Mattie Ashby Sam Ashby Lily Winters Colin Atkinson Fenmore
Baldwin Michael Baldwin Gloria Abbott Bardwell Jeffrey Bardwell Christine Blair Mariah Copeland Hilary Curtis Lauren Fenmore Kevin Fisher Scotty Grainger Devon
Hamilton Reed Hellstrom Anita Lawson Dina Mergeron Chloe Mitchell Leslie Michaelson Abby Newman Chelsea Lawson Christian Newman Connor Newman Faith Newman Katie
Newman Nicholas Newman Nikki Newman Noah Newman Sharon Newman Summer Newman Victor Newman Victoria Newman Stitch Rayburn Barton Shelby Phyllis Summers Esther
Valentine Paul Williams Neil Winters ( hide ) Past characters Kyle Abbott Kelly Andrews Genevieve Atkinson Avery Bailey Clark Eden Baldwin Isabella Braña
Mackenzie Browning Brad Carlton Colleen Carlton Daisy Carter Sheila Carter Chance Chancellor Katherine Chancellor Joe Clark Matt Clark Greg Foster Dr. Snapper
Foster Sam Gibson Diego Guittierez Nathan Hastings Jana Hawkes J.T.
</item 19>

<item 20>
Lynne Hobbs
Chrissie Watts Den Watts Wellard Carl White Carly Wicks David Wicks Dean Wicks Joe Wicks Kevin Wicks Lorraine Wicks Simon Wicks Debbie Wilkins Cindy Williams
James Willmott - Brown Willy May Wright Lists of characters By year : 1985 1986 2017 2018 Others : Flaherty family Dickens Hill inmates The Banned band members
Characters from spin - offs Retrieved from `` https://en.wikipedia.org/w/index.php?title=Lynne_Hobbs&oldid=838104750 '' Categories : EastEnders characters
Fictional characters introduced in 2000 Female characters in television Hidden categories : Articles needing additional references from March 2011 All articles
needing additional references All articles with unsourced statements Articles with unsourced statements from January 2011 Use dmy dates from March 2011 Talk
Contents About Wikipedia Gaeilge Edit links This page was last edited on 24 April 2018 , at 23 : 33 . About Wikipedia
</item 20>
=== END ITEM id=336d269ebb742810 ===

=== ITEM id=741407b04cc682af ===
Gold sentences and facts:
Sentence 0: Rigor mortis is very important in meat technology . The onset of rigor mortis and its resolution partially determine the tenderness of meat . If the post-slaughter meat is immediately chilled to 15 ° C ( 59 ° F ) , a phenomenon known as cold shortening occurs , whereby the muscle sarcomeres shrink to a third of their original length .
  Fact 0.0: Rigor mortis is very important in meat technology
  Fact 0.1: The onset of rigor mortis partially determines the tenderness of meat
  Fact 0.2: The resolution of rigor mortis partially determines the tenderness of meat
  Fact 0.3: If post-slaughter meat is immediately chilled to 15 °C (59 °F), a phenomenon known as cold shortening occurs
  Fact 0.4: Cold shortening is the phenomenon that occurs when post-slaughter meat is immediately chilled to 15 °C (59 °F)
  Fact 0.5: In cold shortening, the muscle sarcomeres shrink to a third of their original length

Retrieved items:
<item 1>
Rigor mortis
Journal of Food Sciences . 25 ( 1 ) : 73 -- 87 . doi : 10.1111 / j. 1365 - 2621.1960. tb17938. x . Retrieved 2 December 2015 . Jump up ^ About.com Jump up ^ ``
Classroom Resources - Argonne National Laboratory '' . Jump up ^ `` Rigor Mortis and Other Postmortem Changes - Burial , Body , Life , Cause , Time , Person ,
Human , Putrefaction . '' Encyclopedia of Death and Dying. 2011 . Web . 4 December 2011 . <
http://www.deathreference.com/Py-Se/Rigor-Mortis-and-Other-Postmortem-Changes.html > . Jump up ^ `` New Zealand Journal of Agricultural Research '' . Jump up ^
Peress , Robin . `` Discovery Health `` Rigor Mortis at the Crime Scene '' '' Discovery Health `` Health Guides '' Discovery Fit & Health , 2011 . Web . 4
December 2011 .
</item 1>

<item 2>
Cellular respiration
The pyruvate is not transported into the mitochondrion , but remains in the cytoplasm , where it is converted to waste products that may be removed from the
cell . This serves the purpose of oxidizing the electron carriers so that they can perform glycolysis again and removing the excess pyruvate . Fermentation
oxidizes NADH to NAD+ so it can be re-used in glycolysis . In the absence of oxygen , fermentation prevents the buildup of NADH in the cytoplasm and provides
NAD+ for glycolysis . This waste product varies depending on the organism . In skeletal muscles , the waste product is lactic acid . This type of fermentation
is called lactic acid fermentation . In strenuous exercise , when energy demands exceed energy supply , the respiratory chain can not process all of the
hydrogen atoms joined by NADH . During anaerobic glycolysis , NAD+ regenerates when pairs of hydrogen combine with pyruvate to form lactate . Lactate formation
is catalyzed by lactate dehydrogenase in a reversible reaction .
</item 2>

<item 3>
Rigor mortis
Preservation Cryopreservation Cryonics Neuropreservation Embalming Maceration Mummification Plastination Prosection Taxidermy Disposal Burial Bed burial Burial
at sea Chariot burial Jar burial Natural burial Premature burial Secondary burial Ship burial Sky burial Space burial Cannibalism Cremation Dismemberment
Excarnation Promession Resomation Beating heart cadaver Body donation Cadaveric spasm Coffin birth Death erection Dissection Gibbeting Postmortem caloricity
Post-mortem interval Other aspects Afterlife Cemetery Consciousness Customs Death mask Eternal oblivion Examination Funeral Grief Intermediate state Internet
Mourning Obituary Resurrection Taboo on the dead Vigil Paranormal Ghosts Near - death experience Near - death studies Necromancy Out - of - body experience
Reincarnation research Séance Legal Abortion law Administration Capital punishment Cause of death Civil death Coroner Death - qualified jury Death certificate
Declared death in absentia Death row Dying declaration Faked death Inquest Legal death Murder Prohibition of death Right to die Suspicious death Trust law Will
Fields Forensic pathology Funeral director Mortuary science Necrobiology Post-mortem chemistry Post-mortem photography Taphonomy Biostratinomy Thanatology Other
Apparent death
</item 3>

<item 4>
Rigor mortis
2011 . Web . 4 December 2011 . < http://www.deathreference.com/Py-Se/Rigor-Mortis-and-Other-Postmortem-Changes.html > . Saladin , Kenneth . Anatomy and
Physiology : The Unity of Form and Function , 6th ed . McGraw - Hill . New York , 2012 . Peress , Robin . `` Discovery Health `` Rigor Mortis at the Crime Scene
'' '' Discovery Health `` Health Guides '' Discovery Fit & Health , 2011 . Web . 4 December 2011 . <
http://health.howstuffworks.com/diseases-conditions/death-dying/rigor-mortis-cause2.htm > . Death Outline In medicine Cell death Necrosis Avascular necrosis
Coagulative necrosis Liquefactive necrosis Gangrenous necrosis Caseous necrosis Fat necrosis Fibrinoid necrosis Temporal lobe necrosis Programmed cell death
AICD Anoikis Apoptosis Autophagy Intrinsic apoptosis Necroptosis Paraptosis Parthanatos Phenoptosis Pseudoapoptosis Pyroptosis Autolysis
</item 4>

<item 5>
Rigor mortis
The sequence may be due to different lactic acid levels among different muscles , which is directly related to the difference in glycogen levels and different
types of muscle fibers . Rigor mortis then spreads to the other muscles , including the internal organs , within the next four to six hours . The onset of rigor
mortis is affected by the individual 's age , sex , physical condition , and muscular build . Rigor mortis may not be perceivable in many infant and child
corpses due to their smaller muscle mass . Applications in meat industry ( edit ) Rigor mortis is very important in meat technology . The onset of rigor mortis
and its resolution partially determine the tenderness of meat . If the post-slaughter meat is immediately chilled to 15 ° C ( 59 ° F ) , a phenomenon known as
cold shortening occurs , whereby the muscle sarcomeres shrink to a third of their original length . Cold shortening is caused by the release of stored calcium
ions from the sarcoplasmic reticulum of muscle fibers , in response to the cold stimulus . The calcium ions trigger powerful muscle contraction aided by ATP
molecules .
</item 5>

<item 6>
Muscle relaxant
Furthermore , several clinical trials indicate that tizanidine has a similar efficacy to other spasmolytic agents , such as diazepam and baclofen , with a
different spectrum of adverse effects . The hydantoin derivative dantrolene is a spasmolytic agent with a unique mechanism of action outside of the CNS . It
reduces skeletal muscle strength by inhibiting the excitation - contraction coupling in the muscle fiber . In normal muscle contraction , calcium is released
from the sarcoplasmic reticulum through the ryanodine receptor channel , which causes the tension - generating interaction of actin and myosin . Dantrolene
interferes with the release of calcium by binding to the ryanodine receptor and blocking the endogenous ligand ryanodine by competitive inhibition . Muscle that
contracts more rapidly is more sensitive to dantrolene than muscle that contracts slowly , although cardiac muscle and smooth muscle are depressed only slightly
, most likely because the release of calcium by their sarcoplasmic reticulum involves a slightly different process . Major adverse effects of dantrolene include
general muscle weakness , sedation , and occasionally hepatitis .
</item 6>

<item 7>
Rigor mortis
ATP is required to cause separation of the actin - myosin cross-bridges during relaxation of muscle . When oxygen is no longer present , the body may continue
to produce ATP via anaerobic glycolysis . When the body 's glycogen is depleted , the ATP concentration diminishes , and the body enters rigor mortis because it
is unable to break those bridges . Additionally , calcium enters the cytosol after death . Calcium is released into the cytosol due to the deterioration of the
sarcoplasmic reticulum . Also , the breakdown of the sarcolemma causes additional calcium to enter the cytosol . The calcium activates the formation of actin -
myosin cross-bridging . Once calcium is introduced into the cytosol , it binds to the troponin of thin filaments , which causes the troponin - tropomyosin
complex to change shape and allow the myosin heads to bind to the active sites of actin proteins .
</item 7>

<item 8>
Muscle relaxant
This allows Na + and Ca 2 + ions to enter the cell and K + ions to leave the cell , causing a depolarization of the end plate , resulting in muscle contraction
. Following depolarization , the acetylcholine molecules are then removed from the end plate region and enzymatically hydrolysed by acetylcholinesterase .
Normal end plate function can be blocked by two mechanisms . Nondepolarizing agents , such as tubocurarine , block the agonist , acetylcholine , from binding to
nicotinic receptors and activating them , thereby preventing depolarization . Alternatively , depolarizing agents , such as succinylcholine , are nicotinic
receptor agonists which mimic Ach , block muscle contraction by depolarizing to such an extent that it desensitizes the receptor and it can no longer initiate
an action potential and cause muscle contraction . Both of these classes of neuromuscular blocking drugs are structurally similar to acetylcholine , the
endogenous ligand , in many cases containing two acetylcholine molecules linked end - to - end by a rigid carbon ring system , as in pancuronium ( a
nondepolarizing agent ) .
</item 8>

<item 9>
Rigor mortis
One such factor is the ambient temperature . When conditions are warm , the onset and pace of rigor mortis are sped up by providing a conducive environment for
the metabolic processes that cause decay . Low temperatures , however , slow them down . Therefore , for a person who dies outside in frozen conditions rigor
mortis may last several days more than normal , so investigators may have to abandon it as a tool for determining time of death . See also ( edit ) Cadaveric
spasm References ( edit ) ^ Jump up to : Saladin , K.S. 2010 . Anatomy & Physiology : 6th edition . McGraw - Hill . ^ Jump up to : Hall , John E. , and Arthur
C. Guyton . Guyton and Hall Textbook of Medical Physiology . Philadelphia , PA : Saunders / Elsevier , 2011 . MD Consult . Web . 26 Jan. 2015 . Jump up ^
Fremery , Donald ( 3 February 1959 ) . `` Biochemistry of Chicken Muscle as Related to Rigor Mortis and Tenderization '' . Journal of Food Sciences . 25 ( 1 ) :
73 -- 87 .
</item 9>

<item 10>
Rigor mortis
Rigor mortis - wikipedia Rigor mortis Jump to : navigation , search This article is about the sign of death . For other uses , see Rigor mortis ( disambiguation
) . Stages of death Pallor mortis Algor mortis Rigor mortis Livor mortis Putrefaction Decomposition Skeletonization Fossilization Rigor mortis ( Latin : rigor
`` stiffness '' , mortis `` of death '' ) or postmortem rigidity , the third stage of death , is one of the recognizable signs of death , caused by chemical
changes in the muscles post mortem , which cause the limbs of the corpse to stiffen . In humans , rigor mortis can occur as soon as 4 hours post mortem .
Contents ( hide ) 1 Physiology 2 Physical changes 3 Applications in meat industry 4 Application in forensic pathology 5 See also 6 References 7 Bibliography
Physiology ( edit ) After death , respiration in an organism ceases , depleting the source of oxygen used in the making of adenosine triphosphate ( ATP ) .
</item 10>

<item 11>
Rigor mortis
By using this site , you agree to the Terms of Use and Privacy Policy . Wikipedia ® is a registered trademark of the Wikimedia Foundation , Inc. , a non-profit
organization . About Wikipedia
</item 11>

<item 12>
Rigor mortis
Parthanatos Phenoptosis Pseudoapoptosis Pyroptosis Autolysis Autoschizis Eschar Immunogenic cell death Ischemic cell death Pyknosis Karyorrhexis Karyolysis
Mitotic catastrophe Suicide gene Abortion Autopsy Brain death Brainstem death Clinical death DOA Death by natural causes Death rattle Dysthanasia End - of -
life care Euthanasia Lazarus sign Lazarus syndrome Medical definition of death Organ donation Terminal illness Unnatural death Lists Causes of death by rate
Expressions related to death Natural disasters People by cause of death Premature obituaries Preventable causes of death Notable deaths by year Unusual deaths
TV actors who died during production Mortality Birthday effect Child mortality Gompertz -- Makeham law of mortality Holiday effect Immortality Biological
Digital Infant mortality Karōshi Maternal death Maternal mortality in fiction Memento mori Micromort Mortality displacement Mortality rate RAMR Mortality
salience Perinatal mortality After death Body Stages Pallor mortis Algor mortis Rigor mortis Livor mortis Putrefaction Decomposition Skeletonization
Fossilization Preservation Cryopreservation Cryonics Neuropreservation Embalming Maceration Mummification
</item 12>

<item 13>
Rigor mortis
Web . 4 December 2011 . < http://health.howstuffworks.com/diseases-conditions/death-dying/rigor-mortis-cause2.htm > Jump up ^ Estimating The Time of Death ,
ExploreForensics < http://www.exploreforensics.co.uk/estimating-the-time-of-death.html Bibliography ( edit ) Bear , Mark F ; Connors , Barry W. ; Paradiso ,
Michael A. , Neuroscience , Exploring the Brain , Philadelphia : Lippincott Williams & Wilkins ; Third Edition ( 1 February 2006 ) . ISBN 0 - 7817 - 6003 - 8
Robert G. Mayer , `` Embalming : history , theory , and practice '' , McGraw - Hill Professional , 2005 , ISBN 0 - 07 - 143950 - 1 `` Rigor Mortis and Other
Postmortem Changes - Burial , Body , Life , Cause , Time , Person , Human , Putrefaction . '' Encyclopedia of Death and Dying. 2011 . Web . 4 December 2011 .
</item 13>

<item 14>
Rigor mortis
The calcium ions trigger powerful muscle contraction aided by ATP molecules . To prevent cold shortening , a process known as electrical stimulation is carried
out , especially in beef carcasses , immediately after slaughter and skinning . In this process , the carcass is stimulated with alternating current , causing
it to contract and relax , which depletes the ATP reserve from the carcass and prevents cold shortening . Application in forensic pathology ( edit ) The degree
of rigor mortis may be used in forensic pathology , to determine the approximate time of death . A dead body holds its position as rigor mortis sets in . If the
body is moved after death , but before rigor mortis begins , forensic techniques such as livor mortis can be applied . If the position in which a body is found
does not match the location where it is found ( for example , if it is flat on its back with one arm sticking straight up ) , that could mean someone moved it .
Several factors also affect the progression of rigor mortis , and investigators take these into account when estimating the time of death . One such factor is
the ambient temperature .
</item 14>

<item 15>
Rigor mortis
chemistry Post-mortem photography Taphonomy Biostratinomy Thanatology Other Apparent death Dark tourism Darwin Awards Dead pool Death and culture Death
anniversary Death anxiety Death deity Personification of death Dying - and - rising god Psychopomp Death camp Death drive Death education Death from laughter
Death hoax Death knell Death march Death messenger Death notification Death panel Death poem Death pose Death - positive movement Death squad Death threat Death
trajectory Dignified death Extinction Fan death Festival of the Dead Fascination with death Homicide Information - theoretic death Last rites Martyr Megadeath
Museum of Death Necronym Necrophilia Necrophobia The Order of the Good Death Predation Sacrifice human animal Spiritual death Suicide Assisted suicide
Thanatosensitivity Undead Voodoo death Portal WikiProject Retrieved from `` https://en.wikipedia.org/w/index.php?title=Rigor_mortis&oldid=837973659 ''
Categories : Signs of death Latin medical phrases Medical aspects of death Forensic pathology Hidden categories : All articles with dead external links Articles
with dead external links from April 2018 Articles with permanently dead external links Use dmy dates from April 2012 Talk Contents About Wikipedia Afrikaans
Беларуская
</item 15>

<item 16>
Brain
In rituals Some archaeological evidence suggests that the mourning rituals of European Neanderthals also involved the consumption of the brain . The Fore people
of Papua New Guinea are known to eat human brains . In funerary rituals , those close to the dead would eat the brain of the deceased to create a sense of
immortality . A prion disease called kuru has been traced to this . For Tanning The brain can be useful to hunters : most animals have enough brain matter for
use in the tanning of their own hides . See also Brain -- computer interface Central nervous system disease List of neuroscience databases Neurological disorder
Neuroplasticity Optogenetics Outline of neuroscience References Jump up ^ Pelvig , DP ; Pakkenberg , H ; Stark , AK ; Pakkenberg , B ( 2008 ) . `` Neocortical
glial cell numbers in human brains '' . Neurobiology of Aging. 29 ( 11 ) : 1754 -- 1762 . doi : 10.1016 / j. neurobiolaging. 2007.04. 013 . PMID 17544173 . Jump
up ^ Yuste , Rafael ; Church , George M.
</item 16>

<item 17>
Rigor mortis
dates from April 2012 Talk Contents About Wikipedia Afrikaans Беларуская Български Català Čeština Deutsch Español Esperanto فارسی Français Gaeilge हिन्दी Bahasa
Indonesia Italiano עברית Қазақша Magyar മലയാളം Nederlands 日本 語 Norsk ਪੰਜਾਬੀ Polski Português Română Русский Simple English Српски / srpski Srpskohrvatski /
српскохрватски Suomi Svenska தமிழ் ไทย Türkçe Українська Tiếng Việt 中文 29 more Edit links This page was last edited on 24 April 2018 , at 04 : 17 . Text is
available under the Creative Commons Attribution - ShareAlike License ; additional terms may apply . By using this site , you agree to the Terms of Use and
Privacy Policy .
</item 17>

<item 18>
Humus
Plant remains , including those that animals digested and excreted , contain organic compounds : sugars , starches , proteins , carbohydrates , lignins , waxes
, resins , and organic acids . Decay in the soil begins with the decomposition of sugars and starches from carbohydrates , which decompose easily as
detritivores initially invade the dead plant organs , while the remaining cellulose and lignin decompose more slowly . Simple proteins , organic acids ,
starches , and sugars decompose rapidly , while crude proteins , fats , waxes , and resins remain relatively unchanged for longer periods of time . Lignin ,
which is quickly transformed by white - rot fungi , is one of the primary precursors of humus , together with by - products of microbial and animal activity .
The humus produced by humification is thus a mixture of compounds and complex biological chemicals of plant , animal , or microbial origin that has many
functions and benefits in soil . Some judge earthworm humus ( vermicompost ) to be the optimal organic manure .
</item 18>

<item 19>
Rigor mortis
In rigor mortis myosin heads continue binding with the active sites of actin proteins via adenosine diphosphate ( ADP ) , and the muscle is unable to relax
until further enzyme activity degrades the complex . Normal relaxation would occur by replacing ADP with ATP , which would destabilize the myosin - actin bond
and break the cross-bridge . However , as ATP is absent , there must be a breakdown of muscle tissue by enzymes ( endogenous or bacterial ) during decomposition
. As part of the process of decomposition , the myosin heads are degraded by the enzymes , allowing the muscle contraction to release and the body to relax .
Decomposition of the myofilaments occurs 48 to 60 hours after the peak of rigor mortis , which occurs approximately 13 hours after death . Physical Changes (
edit ) At the time of death , a condition called `` primary flaccidity '' occurs . Following this , the muscles stiffen in rigor mortis . All muscles in the
body are affected . Starting between two and six hours following death , rigor mortis begins with the eyelids , neck , and jaw .
</item 19>

<item 20>
Muscle relaxant
Retrieved 2010 - 07 - 09 . External links ( edit ) Skeletal Muscle Relaxants at the US National Library of Medicine Medical Subject Headings ( MeSH ) Skeletal
muscle relaxants ( M03 ) Peripherally acting ( primarily antinicotinic , NMJ block ) Non-depolarizing Curare alkaloids Alcuronium Dimethyltubocurarine
Tubocurarine 4 ° ammonium agents ultra-short duration : Gantacurium short duration : Mivacurium Chandonium intermediate duration : Atracurium Cisatracurium
Fazadinium Rocuronium Vecuronium long duration : Doxacurium Dimethyltubocurarine Pancuronium Pipecuronium Laudexium Gallamine unsorted : Hexafluronium (
Hexafluorenium ) Depolarizing Choline derivatives : Suxamethonium ( Succinylcholine ) Polyalkylene derivatives : Hexamethonium ACh release inhibitors Botulinum
toxin Centrally acting Carbamic acid esters Carisoprodol Cyclarbamate Difebarbamate Febarbamate Meprobamate Phenprobamate Styramate Tybamate
</item 20>
=== END ITEM id=741407b04cc682af ===

=== ITEM id=b700e1aa42983ee0 ===
Gold sentences and facts:
Sentence 0: And There's More is a comedy sketch show starring Jimmy Cricket produced by Central Independent Television for ITV from 1985 till 1988.
  Fact 0.0: And There's More is a comedy sketch show.
  Fact 0.1: And There's More stars Jimmy Cricket.
  Fact 0.2: And There's More was produced by Central Independent Television.
  Fact 0.3: And There's More was produced for ITV.
  Fact 0.4: And There's More was produced from 1985 till 1988.
Sentence 1:  He currently lives with his family in Rochdale, North West England.
  Fact 1.0: The person described in this passage currently lives with his family in Rochdale, North West England.
  Fact 1.1: The person described in this passage currently lives in Rochdale.
  Fact 1.2: Rochdale is in North West England.

Retrieved items:
<item 1>
KKBN
KKBN (93.5 FM) The Cabin a radio station since 1986 broadcasting a Country music format since March 2000.

 Licensed to Twain Harte, California, United States, the station serves the greater Mother Lode area comprising Tuolumne and Calaveras Counties with a combined
population of approximately 110,000.

 The station is currently owned by Clarke Broadcasting Corporation.
</item 1>

<item 2>
John Garabedian
John H. Garabedian is an American radio personality and disc jockey born on December 20, 1941 (age 75).

 He is best known as the creator and former long-time host of "Open House Party".

 He has been involved in Massachusetts radio and television stations for over fifty years.

 Garabedian currently owns three homes, all in New England: one in Southborough, Massachusetts, another on Cape Cod, and a cabin-like home in Cabot, Vermont.
</item 2>

<item 3>
Rubin Schron
Other buildings he owns include the Monterey, a 521-unit rental multifamily building on Manhattan's Upper East Side; over the decades, Schron has also amassed a
portfolio of Mitchell-Lama apartment buildings whose values have been skyrocketing to record values, after reverting to market rates when government subsidies
expired.

 In 2007, he sold nearly 4,000 units of former Mitchell-Lama properties in five complexes in Harlem and on Roosevelt Island for $940 million.

 Schron, who practices Orthodox Judaism, has eight children and 50 grandchildren.

 He and his family have lived in the same single-family home in Brooklyn for many decades.
</item 3>

<item 4>
Standard Star Building
The Standard Star Building is a historic commercial structure located in the Downtown section of New Rochelle, Westchester County, New York.

 The building, designed by architect Lawrence J. Barnard, was completed in 1924 and is an architecturally significant example of the Italian Renaissance style
in New Rochelle.

 Although it has been altered, these changes occurred only on the Le Count Place façade and the interior of the building.

 The original Standard Star building exterior remains largely unchanged.

 It is further historically significant for its association with a long-published New Rochelle newspaper covering life in New Rochelle.
</item 4>

<item 5>
The entries describe U.S. communities, infrastructure and historic sites: Clermont, Iowa, has Montauk and “The Straight Story” filming locations; Clearfield
County’s rural Pennsylvania school district serves about 19,000. North Dakota’s H-T Ranch was a major cattle and horse operation. Pennsylvania’s Toland began as
a clay-company village; New Jersey entries cover suburban developments and mill communities. Other highlights include North Carolina’s Lucas Mansion, D.C.’s
Congress Heights neighborhoods and Metro station
</item 5>

<item 6>
John Steiner
John Steiner (born 7 January 1941 in Chester, Cheshire) is an English actor.

 Tall, thin and gaunt, Steiner attended the Royal Academy of Dramatic Arts and worked for a few years at the BBC.

 Steiner featured in a lead role in a television production of "Design for Living" by Noël Coward.

 Later he found further work primarily in films including "Marat/Sade" (1967), and the original "Bedazzled" (1967) with Peter Cook and Dudley Moore.

 In 1969, Steiner was hired to play a part in the spaghetti western "Tepepa", and also appeared opposite Franco Nero in "White Fang", directed by Lucio Fulci.
</item 6>

<item 7>
Live in Old Smokey
Live in Old Smokey is a live CD by English singer/songwriter Linda Lewis recorded at Ronnie Scott's in London and issued in 2006.
</item 7>

<item 8>
Tiffany Theater
The Tiffany Theater was the first theater located on the Sunset Strip in West Hollywood, California.

 Located just west of La Cienega, it stood between the Playboy Club and Dino’s Lodge restaurant.

 Before being converted from the Mary Webb Davis Modeling School office at 8532 W. Sunset Blvd to a movie theater, the building had been seen in the 1958-1964
television series "77 Sunset Strip" as the office for detectives Efrem Zimbalist, Jr.

, Roger Smith, and Edd Byrnes.
</item 8>

<item 9>
Elizabeth Austin (writer)
Elizabeth Austin (born 1958) is an American writer living in Oak Park, Illinois.

 Austin has lived in the Midwestern United States all her life.

 She began her journalism career at the now-defunct City News Bureau of Chicago and has written articles for national news magazines such as "Newsweek" and
"Time", in addition to a wide range of other national and regional publications, such as "People", and the "Chicago Tribune".

 She has also written for "The Washington Monthly, Ladies Home Journal, Good Housekeeping, Self", and "Shape".

 She has often written about medicine and health care.

 Austin also has been heard on WBEZ, the National Public Radio station in Chicago, as well as the BBC in the UK and Scotland.

 She has appeared on the Today Show and on ITV in Europe.
</item 9>

<item 10>
Terry Ray (actor)
He wrote and starred in two more shows at the Dorothy Chandler Pavilion, one co-starring Amanda Bynes and the other Hilary Duff.

<br><br>Terry is also the voice of the "Gaydar Gun", a spinoff toy from the film Gaydar.
</item 10>

<item 11>
Zachary Throne
As a singer, Zachary has sung on many TV and radio jingles.

 He provided the singing voice for the character, "Mark Winkle" on the television series, "California Dreams" as well as the singing voice for the character,
"Greg Brady" in the films, "The Brady Bunch Movie" and "A Very Brady Sequel".

 Currently, he resides in Las Vegas, Nevada where he performs in many shows.

 From 2012-2014, he was the lead singer/lead guitar player/bass player for the Sin City Sinners, a group that also featured former Faster Pussycat guitarist and
co-founder Brent Muscat as well as Slash bass player, Todd Kerns.

 .

 With the group, he recorded two albums, "DIVEBAR Days Revisited" and "A Sinners Christmas 2", both released in 2013.
</item 11>

<item 12>
Araby Lockhart (born 1926) is a Canadian stage and television actress known for *Capote*, *Police Academy*, Hart House Theatre and the Straw Hat Players; she
also led the Actors’ Fund of Canada. American voice actress Rebecca Forstadt (born 1953), also known as Reba West, voiced young female characters in animated
series. Her career included melodrama at Knott’s Berry Farm, television wardrobe work, Los Angeles theater, and film roles.
</item 12>

<item 13>
Rock Star (TV series)
Rock Star is a television series produced by Mark Burnett, David Goffin, and Lisa Hennessy in which aspiring singers from all around the world competed to
become the lead singer of a featured group.

 It debuted on CBS on July 11, 2005, to mediocre ratings.

 The show was hosted by television personality and commercial spokeswoman Brooke Burke and Jane's Addiction & Red Hot Chili Peppers lead guitarist Dave Navarro.

 In Australian band INXS chose J.D. Fortune as their new lead singer.

 For , the band Rock Star Supernova chose Lukas Rossi as the lead singer of their new supergroup.
</item 13>

<item 14>
Mayor of the Sunset Strip
Mayor of the Sunset Strip is a 2003 documentary film on the life of Rodney Bingenheimer directed by George Hickenlooper, and produced by Chris Carter.

 In 2011, Craig Hlavaty of the "Houston Press" named "Mayor of the Sunset Strip" at number eight on the paper's list of "The 31 Best Music Documentaries of All
Time".

 The film won the Best Documentary Feature at the 2004 Santa Barbara International Film Festival.
</item 14>

<item 15>
Terry Ray (actor)
Terry Ray (born February 12, 1961) is an American actor, screenwriter, and producer.

 Some of his work includes "Gaydar" and "Cost of Living" (2009).

 Ray is the creator and writer of "here!

 TV"'s sitcom "From Here on OUT", the first original gay sitcom created by a gay network.

 Terry stars in the sitcom, along with Juliet Mills, Suzanne Whang and T.J. Hoban.

<br><br>Terry Ray's 1987 appearance on Scrabble (game show) is noted as number 3 in the "10 Great Gay Moments in Game Show History", after Charles Nelson Reilly
and Paul Lynde.

 In the same appearance, Terry was also named as one of the "5 Weirdest Game Show Contestants Ever", by Movieline.

<br><br>Terry’s first professional writing job was the stage performance “Hollywood Goes Classical" at the venerable Dorothy Chandler Pavilion starring Mickey
Rooney, Michael York, Dean Jones, Rhonda Fleming and several other classic film stars.
</item 15>

<item 16>
Hotel Kenmore Hall
Hotel Kenmore Hall is a 22-story single room occupancy hotel located at 145 East 23rd Street in the Gramercy section of Manhattan, designed by architect Maurice
Deutsch and constructed in 1927.

 Author Nathanael West lived and worked at the hotel as a night manager in the early years after the hotel opened; one of West's real-life experiences at the
hotel inspired the incident between Romola Martin and Homer Simpson that would later appear in "The Day of the Locust" (1939).

 West allowed friends like Edmund Wilson, Erskine Caldwell, S. J. Perelman and Maxwell Bodenheim free room and meals.

 Dashiell Hammett finished "The Maltese Falcon" here
</item 16>

<item 17>
And There's More
And There's More is a comedy sketch show starring Jimmy Cricket produced by Central Independent Television for ITV from 1985 till 1988.
</item 17>

<item 18>
Bob Thomas (actor)
Bob Thomas (born March 1, 1954 in Appalachia, Virginia ) is a radio personality, actor, and writer.

 He was one of the top radio announcers in Knoxville, Tennessee for 25 years.

 As an actor, he has appeared in many films and hundreds of commercials.

 He wrote two episodes of the popular TV show "Lizzie McGuire".

 In 2004, his voice was heard as "Slammin' Sammy" in the film "Friday Night Lights".
</item 18>

<item 19>
Kathryn Drysdale
Kathryn Drysdale (born December 1981) is an English actress known for her role as Grace Shelley in The West End show "The Ruling Class" opposite James Mcavoy,
as Taylor in the movie "St Trinian's", Rhoda Swartz in Mira Nair's Vanity Fair, and Louise Brooks in the BBC comedy series "Two Pints of Lager and a Packet of
Crisps" from 2001 until her departure from the show in 2009.

 She has also starred in the fourth series of the ITV sitcom "Benidorm" and as Brownwell in William Boyd's award-winning "Any Human Heart" opposite Jim
Broadbent.

 She previously worked with Broadbent on Mira Nair's feature adaptation of William Thackery's "Vanity Fair" starring Reese Witherspoon.

 She played the role of mixed-race heiress Rhoda Swartz.

 She is also known for her role as Lizzie in the drama series "Tripping Over" by Mike Bullen.

 She appeared in "Doctor Who" as Bliss in the episode "Love & Monsters".

 She currently plays Meghan Markle in season 2 of "The Windsors".
</item 19>

<item 20>
Amy O'Neill
Amy O'Neill (born July 8, 1971) is an American performer and former actress.

 After appearing in several sitcoms and starring as Molly Stark on "The Young and the Restless" in 1986, she was cast in her notable role as Amy Szalinski in
the 1989 Disney film, "Honey, I Shrunk the Kids", for which she was nominated for a Young Artist Award.

 She reprised her role as Amy Szalinski in the 1992 sequel, "Honey, I Blew Up the Kid" and appeared as Lisa Barnes in "Where's Rodney?

".
</item 20>
=== END ITEM id=b700e1aa42983ee0 ===
